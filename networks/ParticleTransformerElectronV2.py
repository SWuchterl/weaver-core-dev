"""Electron lepton-ID transformer, v2.

This file is additive: it imports `ParticleTransformer.py` and replaces only the
pieces that change. `ParticleTransformer.py`, `ParT.py`, `run_electron.sh`,
`scripts/train_electron.sh` and the v1 configs stay untouched, so the v1 run
keeps working.

Three changes against v1 (`ParticleTransformerTaggerElectron`):

1. Calorimeter-aware pairwise features. `pairwise_lv_fts_ecal` keeps the four v1
   kinematic features and adds six more: two rechit-time features, two
   crystal-index features, and two lepton-referenced geometry features. Every
   one is symmetric under i <-> j, so `PairEmbed` keeps the cheap lower-triangle
   path. v1 could not do this: `PairEmbed.is_symmetric` is hard-wired to
   `pairwise_lv_dim <= 5`, and crossing that limit costs a factor 22.

2. A learned object-type pair bias. Token type depends only on position in the
   sequence, and the per-collection trimmers give every sample in a batch the
   same collection lengths. The bias is therefore one `(1, num_heads, N, N)`
   tensor, not a per-pair lookup: cost N^2 * num_heads instead of
   batch * N^2 * num_heads. Zero-initialised, so training starts exactly as if
   the bias were absent. Without it a single MLP must read the same four numbers
   for a rechit-rechit pair and for an SV-lepton pair, which mean different
   things.

3. Chunked pair embedding. `Conv1d` falls back to a 64-bit index kernel above
   2**31 tensor elements and becomes about 77x slower. At batch 1024 with 273
   tokens v1 crosses that limit on high-multiplicity batches, which is what
   makes the step time erratic. `PairEmbedV2._embed_pairs` splits the pair axis
   to stay below the limit. Below the limit it calls the parent unchanged, so
   the common case is numerically identical to v1.

Vector layout. `v` carries 12 channels instead of 4:

    0..3  px, py, pz, energy
    4     eta_rel   (relative to the lepton)
    5     phi_rel   (relative to the lepton)
    6     t         (rechit time minus cluster time, ns; 0 if absent)
    7     sigma_t   (rechit time error, ns; 0 means "no time information")
    8     i1        (ieta_rel in the barrel, ix_rel in the endcap)
    9     i2        (iphi_rel in the barrel, iy_rel in the endcap)
    10    region    (+1 barrel, -1 endcap, 0 not a rechit)
    11    type      (0 PF, 1 SV, 2 LT, 3 RH, 4 lepton) -- built by the tagger

The data config supplies channels 0..10 for `rh_vectors` and 0..5 for the other
collections. The tagger pads the short collections with zeros and appends the
type channel, so the yaml stays short.
"""

import os
from functools import partial

import torch
import torch.nn as nn

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")

# --- vector layout ---------------------------------------------------------
V_DIM_RH = 11  # channels the data config supplies for `rh_vectors`
V_DIM_OTHER = 6  # channels the data config supplies for the other collections
V_DIM = 12  # channels `pairwise_lv_fts_ecal` expects (V_DIM_RH + type)
TYPE_CH = 11  # index of the type channel in `v`

PAIR_DIM = 10  # pair features emitted by `pairwise_lv_fts_ecal`
NUM_OBJECT_TYPES = 5
DIAG_HIDDEN = 16  # hidden width of the diagonal self-attention gate

# cuDNN/cuBLAS switch to a much slower 64-bit index kernel at 2**31 tensor
# elements. Stay below with a margin, so a batch of 512 x 37401 tril pairs x 64
# channels (1.22e9) still runs in one piece and only larger cases are split.
MAX_CONV_ELEMENTS = 2**31 - 2**28


def _asinh_nonneg(x):
    """`asinh(x)` for x >= 0, decomposed into ONNX-exportable primitives.

    The TorchScript ONNX exporter has no symbolic for `aten::asinh`, so the
    closed form is used instead. It is exact and free of cancellation for
    x >= 0, which holds for every call site below (all arguments are absolute
    values).
    """
    return torch.log(x + (x * x + 1.0).sqrt())



def pairwise_lv_fts_ecal(xi, xj, num_outputs=PAIR_DIM, eps=1e-8, use_ecal_pairwise=True):
    """Symmetric pair features for a mixed particle + rechit sequence.

    `xi`, `xj`: (N, V_DIM, ...). Returns (N, PAIR_DIM, ...).

    `use_ecal_pairwise=False` zeroes channels 4..9 (time, crystal index, and
    lepton-referenced geometry) instead of computing them, for an ablation
    against the v1 pair feature set. `PAIR_DIM` is unchanged either way, so
    `pair_embed_dims` and the checkpoint shape do not depend on the switch.
    """
    assert num_outputs == PAIR_DIM, f"pairwise_lv_fts_ecal emits {PAIR_DIM} channels, got {num_outputs}"

    # 0..3: unchanged v1 kinematics -- ln(kt), ln(z), ln(dR), ln(m^2)
    outputs = [ParT.pairwise_lv_fts_pp(xi[:, :4], xj[:, :4], num_outputs=4, eps=eps)]

    if not use_ecal_pairwise:
        # `outputs[0]` is already broadcast to the real pairwise shape
        # (dense (N,4,L,L) in the flop-profiling path, sparse (N,4,n_pairs) in
        # the real forward path). `xi` alone is not always broadcast the same
        # way in the dense path, so derive the pad shape from `outputs[0]`.
        zeros = outputs[0][:, :1].expand(-1, PAIR_DIM - 4, *([-1] * (outputs[0].dim() - 2))) * 0.0
        outputs.append(zeros)
        return torch.cat(outputs, dim=1)

    # 4..5: rechit time. `t` is already cluster-relative, so t_i - t_j is the raw
    # time difference. `sigma_t == 0` marks a missing or invalid time.
    ti, si = xi[:, 6:7], xi[:, 7:8]
    tj, sj = xj[:, 6:7], xj[:, 7:8]
    has_t = ((si > 0) & (sj > 0)).to(xi.dtype)
    dt = (ti - tj).abs()
    outputs.append(_asinh_nonneg(0.5 * dt) * has_t)
    # significance: the physical variable, because sigma_t spans 0.6 to 4 ns
    outputs.append((dt / (si * si + sj * sj).clamp(min=1e-4).sqrt()).clamp(max=50.0) * has_t)

    # 6..7: crystal-index distance, split into an eta-like and a phi-like term so
    # the network sees the bremsstrahlung anisotropy. Defined only inside one
    # calorimeter region: the barrel (ieta, iphi) and endcap (ix, iy) index
    # systems are not comparable.
    ri, rj = xi[:, 10:11], xj[:, 10:11]
    same_region = ((ri == rj) & (ri != 0)).to(xi.dtype)
    outputs.append(_asinh_nonneg((xi[:, 8:9] - xj[:, 8:9]).abs()) * same_region)
    outputs.append(_asinh_nonneg((xi[:, 9:10] - xj[:, 9:10]).abs()) * same_region)

    # 8..9: geometry seen from the lepton. These are three-body observables that
    # plain self-attention can only build over two or more layers.
    eta_i, phi_i = xi[:, 4:5], xi[:, 5:6]
    eta_j, phi_j = xj[:, 4:5], xj[:, 5:6]
    rho_i = (eta_i * eta_i + phi_i * phi_i).clamp(min=1e-6).sqrt()
    rho_j = (eta_j * eta_j + phi_j * phi_j).clamp(min=1e-6).sqrt()
    outputs.append(_asinh_nonneg(10.0 * (rho_i - rho_j).abs()))
    outputs.append((eta_i * eta_j + phi_i * phi_j) / (rho_i * rho_j))

    return torch.cat(outputs, dim=1)


class PairEmbedV2(ParT.PairEmbed):
    """`PairEmbed` with the calorimeter pair features, a type bias, and chunking."""

    def __init__(self, dims, num_object_types=NUM_OBJECT_TYPES, eps=1e-8,
                 use_ecal_pairwise=True, use_type_bias=True, use_diag_gate=True, **kwargs):
        # Build the parent with `PAIR_DIM` so the MLP gets the right input width.
        # `pairwise_lv_type="pp"` is a placeholder; both the feature function and
        # the symmetry flag are replaced right after.
        super().__init__(PAIR_DIM, 0, dims, pairwise_lv_type="pp", eps=eps, **kwargs)
        self.pairwise_lv_fts = partial(
            pairwise_lv_fts_ecal, num_outputs=PAIR_DIM, eps=eps, use_ecal_pairwise=use_ecal_pairwise
        )
        # every feature in `pairwise_lv_fts_ecal` is symmetric under i <-> j
        self.is_symmetric = True
        self.num_object_types = num_object_types
        # `use_type_bias`/`use_diag_gate` gate `_static_bias` below. The
        # parameters are always allocated regardless of the switch, so a
        # checkpoint trained with one setting still loads with another (the
        # unused weights just go unread).
        self.use_type_bias = use_type_bias
        self.use_diag_gate = use_diag_gate
        self.type_bias = nn.Embedding(num_object_types * num_object_types, dims[-1])
        nn.init.zeros_(self.type_bias.weight)  # start identical to "no bias"
        # Per-head self-attention gate on the diagonal.
        #
        # v1 got one for free: `remove_self_pair=False` sent the i == i pair
        # features through the pair MLP. Of those four features only ln(m2)
        # varies, because dR = 0 and z = 1/2 for an object with itself. So v1's
        # diagonal bias is exactly a per-head function of the object's own mass,
        # and the trained checkpoints use it hard: per-head self-attention weight
        # from 0 % to 33 % against 1.4 % for a neutral bias, and a spread across
        # mass groups of up to 4.6 off-diagonal sigma.
        #
        # v2 drops the diagonal from the pair statistics, so the gate is rebuilt
        # here with the same input, ln(m2), its own BatchNorm, and a cost of
        # O(seq_len) instead of O(seq_len^2). The last layer starts at zero, so
        # training begins as if the gate were absent.
        self.diag_embed = nn.Sequential(
            nn.BatchNorm1d(1),
            nn.Conv1d(1, DIAG_HIDDEN, 1),
            nn.BatchNorm1d(DIAG_HIDDEN),
            nn.GELU(),
            nn.Conv1d(DIAG_HIDDEN, dims[-1], 1),
        )
        nn.init.zeros_(self.diag_embed[-1].weight)
        nn.init.zeros_(self.diag_embed[-1].bias)


    def _conv_chunked(self, conv, x):
        """`conv(x)` split along the pair axis to stay under the 32-bit index limit.

        A 1x1 convolution is independent per pair element, so splitting it is
        exact. Only the convolutions are split; the BatchNorms still see the
        whole tensor, so the statistics are unchanged.
        """
        if self.for_onnx:
            # single-lepton inference never comes near the limit, and a Python
            # branch on a traced shape would be baked into the graph anyway
            return conv(x)
        batch, _, num_pairs = x.shape
        width = max(conv.in_channels, conv.out_channels)
        budget = MAX_CONV_ELEMENTS // max(batch * width, 1)
        if num_pairs <= budget or budget < 1:
            return conv(x)
        return torch.cat([conv(x[..., lo : lo + budget]) for lo in range(0, num_pairs, budget)], dim=-1)

    def _embed_seq(self, seq, x):
        for module in seq:
            x = self._conv_chunked(module, x) if isinstance(module, nn.Conv1d) else module(x)
        return x

    def _embed_pairs(self, x, uu):
        # mirrors `PairEmbed._embed_pairs`, but routes the convolutions through
        # `_conv_chunked`
        elements = None
        if x is not None:
            elements = self._embed_seq(self.embed, x)
        if uu is not None:
            fts = self._embed_seq(self.fts_embed, uu)
            elements = fts if elements is None else elements + fts
        return elements

    def _static_bias(self, x):
        """(batch, out_dim, seq_len, seq_len) bias that needs no pair enumeration.

        Two terms, each independently switchable. The object-type pair bias
        depends only on position, and the per-collection trimmers give every
        sample in the batch the same collection lengths, so one row of `x`
        defines it for the whole batch. The diagonal gate depends on each
        object's own mass, so it is per sample, but it still costs
        O(seq_len), not O(seq_len^2).
        """
        t = x[0, TYPE_CH].long()  # (seq_len,)
        seq_len = t.size(0)
        bias = x.new_zeros(1, self.type_bias.embedding_dim, seq_len, seq_len)
        if self.use_type_bias:
            ti, tj = t.unsqueeze(-1), t.unsqueeze(-2)
            idx = torch.minimum(ti, tj) * self.num_object_types + torch.maximum(ti, tj)
            bias = bias + self.type_bias(idx).permute(2, 0, 1).unsqueeze(0)  # (1, out_dim, L, L)
        if self.use_diag_gate:
            lnm2 = torch.log(ParT.to_m2(x[:, :4], eps=1e-8))  # (batch, 1, seq_len)
            gate = self.diag_embed(lnm2).unsqueeze(-1)  # (batch, out_dim, seq_len, 1)
            eye = torch.eye(seq_len, dtype=x.dtype, device=x.device)
            bias = bias + gate * eye
        return bias

    def forward(self, x, uu=None, mask=None):
        y = super().forward(x, uu=uu, mask=mask)
        if x is not None:
            # Padded pairs are left unmasked here: padded keys are already killed
            # by `key_padding_mask`, and padded queries are never read.
            y = y + self._static_bias(x)
        return y


class ParticleTransformerV2(ParT.ParticleTransformer):
    """`ParticleTransformer` whose pair embedding is a `PairEmbedV2`."""

    def __init__(self, num_object_types=NUM_OBJECT_TYPES,
                 use_ecal_pairwise=True, use_type_bias=True, use_diag_gate=True, **kwargs):
        kwargs["pair_input_type"] = "pp"
        kwargs["pair_input_dim"] = PAIR_DIM
        super().__init__(**kwargs)
        assert self.pair_embed is not None, "ParticleTransformerV2 requires `pair_embed_dims`"
        old = self.pair_embed
        # reuse the parent's own choices instead of re-deriving them here
        use_bias = next(m.bias is not None for m in old.modules() if isinstance(m, nn.Conv1d))
        self.pair_embed = PairEmbedV2(
            (*kwargs["pair_embed_dims"], kwargs.get("num_heads", 8)),
            num_object_types=num_object_types,
            use_ecal_pairwise=use_ecal_pairwise,
            use_type_bias=use_type_bias,
            use_diag_gate=use_diag_gate,
            remove_self_pair=old.remove_self_pair,
            use_pre_activation_pair=kwargs.get("use_pre_activation_pair", True),
            use_bias=use_bias,
            for_onnx=old.for_onnx,
            sparse_eval=old.sparse_eval,
        )


class ParticleTransformerTaggerElectronV2(nn.Module):
    """Electron tagger: PF + LT + SV + rechits + the lepton itself.

    `sv_input_dim`/`lt_input_dim` are optional (default `None`), same pattern
    as `ParticleTransformerTaggerMuon`: pass `None` (or leave a data config's
    `sv_features`/`lt_features` group out entirely, see
    `electron_ParT_unwnone_withRHv2_noSV.yaml` / `_noLT.yaml`) to drop that
    branch instead of feeding it. `TYPE_IDS` stays fixed at 5 regardless --
    `PairEmbedV2`'s type-bias table just carries unused rows for a dropped
    type, which is harmless.

    `forward()` takes `*args`, not named kwargs: weaver's `train.py` always
    calls `model(*inputs)` positionally, with `inputs` built from
    `data_config.input_names` -- so when a branch is dropped from the yaml's
    `inputs:` list, the tensor tuple shrinks by one group, and a fixed
    keyword-positional signature silently shifts every later branch's
    tensors into the wrong slot (this crashed the first version of this
    ablation: SV missing shifted RH into SV's slot and left `lepton_x` as
    `None`). `self.branches` -- built in the same `pf, lt, sv, rh, lepton`
    order the data config's `inputs:` block uses -- maps the positional
    tuple to the right trimmer/embed dynamically instead, the same fix
    `ParticleTransformerTaggerMuon` already uses for its own optional LT/SV.
    """

    TYPE_IDS = (0, 1, 2, 3, 4)  # pf, sv, lt, rh, lepton -- kept as a tuple, V3/Windowed unpack it

    def __init__(
        self,
        pf_input_dim,
        rh_input_dim,
        lepton_input_dim,
        sv_input_dim=None,
        lt_input_dim=None,
        npf_input_dim=None,
        num_classes=None,
        # network configurations
        remove_self_pair=True,
        use_pre_activation_pair=True,
        # ablation switches on the v2 pairwise mechanism, see PairEmbedV2
        use_ecal_pairwise=True,
        use_type_bias=True,
        use_diag_gate=True,
        embed_dims=(128, 512, 128),
        pair_embed_dims=(64, 64, 64),
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params=None,
        fc_params=(),
        activation="gelu",
        # misc
        version=1,
        weight_init="moco",
        fix_init=True,
        trim=True,
        for_inference=False,
        use_amp=False,
        compile_model=False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.use_amp = use_amp

        # canonical order matches the data config's `inputs:` block (pf, npf, lt,
        # sv, rh, lepton), which is the order weaver's dataloader positionally
        # feeds `forward()` in -- see the class docstring.
        t_pf, t_sv, t_lt, t_rh, t_lep = self.TYPE_IDS
        branch_dims = [
            ("pf", pf_input_dim, t_pf),
            # optional: trees with charged and neutral PF stored separately; same object type as pf
            ("npf", npf_input_dim, t_pf),
            ("lt", lt_input_dim, t_lt),
            ("sv", sv_input_dim, t_sv),
            ("rh", rh_input_dim, t_rh),
            ("lepton", lepton_input_dim, t_lep),
        ]
        self.branches = [name for name, dim, _ in branch_dims if dim]
        self.branch_type_ids = {name: tid for name, dim, tid in branch_dims if dim}
        for name, dim, _ in branch_dims:
            if not dim:
                continue
            setattr(self, f"{name}_trimmer", ParT.SequenceTrimmer(enabled=trim and not for_inference))
            setattr(self, f"{name}_embed", ParT.Embed(dim, embed_dims, activation=activation))

        self.part = ParticleTransformerV2(
            input_dim=embed_dims[-1],
            num_classes=num_classes,
            num_object_types=len(self.TYPE_IDS),
            remove_self_pair=remove_self_pair,
            use_pre_activation_pair=use_pre_activation_pair,
            use_ecal_pairwise=use_ecal_pairwise,
            use_type_bias=use_type_bias,
            use_diag_gate=use_diag_gate,
            embed_dims=[],
            pair_embed_dims=pair_embed_dims,
            num_heads=num_heads,
            num_layers=num_layers,
            num_cls_layers=num_cls_layers,
            block_params=block_params,
            cls_block_params=cls_block_params,
            fc_params=fc_params,
            activation=activation,
            version=version,
            weight_init=weight_init,
            fix_init=fix_init,
            trim=False,
            for_inference=for_inference,
            use_amp=use_amp,
            compile_model=compile_model,
        )

    @torch.jit.ignore
    def no_weight_decay(self):
        # The type bias must escape weight decay: v1's learned self-attention
        # gate reached -9 sigma, and decay pulling such a value toward 0 is a
        # plausible reason its pair BatchNorm gain never grew to compensate the
        # diagonal. `diag_embed` is a small network, so it keeps its decay.
        return {"part.cls_token", "part.pair_embed.type_bias.weight"}

    @staticmethod
    def _widen(v, type_id):
        """Bring a `V_DIM_OTHER`-channel vector up to `V_DIM`, with its type id."""
        pad = v.new_zeros(v.size(0), V_DIM_RH - V_DIM_OTHER, v.size(2))
        type_ch = v.new_full((v.size(0), 1, v.size(2)), float(type_id))
        return torch.cat([v, pad, type_ch], dim=1)

    @staticmethod
    def _tag(v, type_id):
        """Append the type channel to an already-`V_DIM_RH`-channel vector."""
        return torch.cat([v, v.new_full((v.size(0), 1, v.size(2)), float(type_id))], dim=1)

    def forward(self, *args):
        # args: (x, v, mask) triplets, one per entry in self.branches, in that
        # order -- matches how the dataloader positionally feeds tensors built
        # from data_config.input_names (itself derived from the yaml's
        # `inputs:` group order). See the class docstring: do not switch this
        # back to named kwargs.
        n_branches = len(self.branches)
        if len(args) != 3 * n_branches:
            raise ValueError(
                f"ParticleTransformerTaggerElectronV2: expected {3 * n_branches} input "
                f"tensors for branches {self.branches}, got {len(args)}. Check "
                f"that the data config's `inputs:` groups match pf(+lt)(+sv)+rh+lepton."
            )

        with torch.no_grad():
            xs, v_parts, mask_parts = [], [], []
            for i, name in enumerate(self.branches):
                x, v, mask = args[3 * i], args[3 * i + 1], args[3 * i + 2]
                x, v, mask, _ = getattr(self, f"{name}_trimmer")(x, v, mask)
                xs.append(x)
                tid = self.branch_type_ids[name]
                v_parts.append(self._tag(v, tid) if name == "rh" else self._widen(v, tid))
                mask_parts.append(mask)
            v = torch.cat(v_parts, dim=2)
            mask = torch.cat(mask_parts, dim=2)

        x = torch.cat([getattr(self, f"{name}_embed")(t) for name, t in zip(self.branches, xs)], dim=1)

        return self.part(x, v, mask)
