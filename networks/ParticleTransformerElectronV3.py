"""Electron lepton-ID transformer, v3: a separate rechit encoder.

This is `ELECTRON_RECHITS_FINDINGS.md` section 7b, "Option 6", the
transformer variant (not the CNN variant). It is additive: it imports
`ParticleTransformer.py` and `ParticleTransformerElectronV2.py` and adds one
new stage in front of them. Nothing in v1 or v2 is changed.

    rh_x, rh_v, rh_mask (up to 100-200 rechits)
                |
        RHLocalEncoder: embed each rechit, run a few PLAIN self-attention
        layers over the rechits only, then a small set of learned queries
        (`num_clusters`, 8-16) pool the rechit sequence down by
        cross-attention.
                |
        `num_clusters` cluster tokens (x, and an aggregated 4-vector v)
                |
    pf, sv, lt, [cluster tokens], lepton --> the unchanged v2 main ParT
    (PairEmbedV2, type bias, diagonal gate) --> 5 classes

Why this is cheaper than feeding all 100-200 rechits to the main stage
directly: the main stage's cost is dominated by `PairEmbedV2`, a multi-layer
Conv1d+BatchNorm MLP evaluated on every pair. Its cost scales with the
*square* of the sequence length. Shrinking the sequence from ~165 tokens
(60 PF + 6 LT + 6 SV + 100 RH - 1... see below + 1 lepton) to ~85 tokens
(60 PF + 6 LT + 6 SV + 16 clusters + 1 lepton) cuts that dominant term by
roughly (165/85)^2 ~= 3.8x. The local encoder itself is cheap: it uses plain
scaled-dot-product self-attention (`ParT.Block`/`ParT.Attention`), which has
no per-pair MLP, so running it over 100-200 rechits costs much less than
running `PairEmbedV2` over the same rechits would.

A note on "windowed" attention: a dense additive mask does NOT reduce the
number of dot products a standard attention layer computes; `Q @ K^T` is
still a full (L, L) matmul regardless of masking. So `use_geom_bias` below is
a soft, cheap (no MLP, one scalar per head) locality bias on top of full
attention, not a hard window and not a source of FLOP savings. It is there
only to give the local encoder the same "nearby crystals matter most"
inductive bias the doc's `RHs_i1`/`RHs_i2` features already give the main
model's pairwise block.

The 4-vector given to each cluster token is the same softmax weights that
built its embedding, applied to the raw rechit 4-vectors (`rh_v`, channels
0-10 from `ParticleTransformerElectronV2.V_DIM_RH`). It is an
attention-weighted "cluster centroid" 4-vector, not the sum of a physical
cluster's constituents; it lets the unchanged main-stage `PairEmbedV2`
compute ln(kt)/ln(z)/ln(dR)/ln(m2)/etc. between a cluster token and a PF
candidate, the same way it already does for a single rechit.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")
V2 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2")


class RHPool(nn.Module):
    """`num_clusters` learned queries cross-attend once over the local-encoded
    rechit sequence. Returns the pooled embeddings and the attention weights
    (needed to also pool the raw 4-vector, see `RHLocalEncoder.forward`)."""

    def __init__(self, embed_dim, num_clusters, num_heads=4):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_clusters = num_clusters
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Parameter(torch.randn(1, num_clusters, embed_dim) * 0.02)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, key_padding_mask):
        # x: (N, L, D); key_padding_mask: (N, L) bool, True = padded object
        N, L, D = x.shape
        M, H, hd = self.num_clusters, self.num_heads, self.head_dim

        # a lepton with 0 valid rechits would otherwise mask an entire row and
        # make softmax return NaN; un-mask those rows instead (harmless: the
        # pooled tokens for such a lepton just average noise, same as an
        # empty rechit collection already does for the raw-rechit path).
        fully_padded = key_padding_mask.all(dim=1, keepdim=True)
        eff_mask = key_padding_mask & ~fully_padded

        q = self.q_proj(self.norm_q(self.query)).expand(N, -1, -1)
        kv = self.norm_kv(x)
        k, v = self.k_proj(kv), self.v_proj(kv)

        q = q.view(N, M, H, hd).transpose(1, 2)  # (N,H,M,hd)
        k = k.view(N, L, H, hd).transpose(1, 2)  # (N,H,L,hd)
        v = v.view(N, L, H, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / (hd ** 0.5)  # (N,H,M,L)
        logits = logits.masked_fill(eff_mask.view(N, 1, 1, L), float("-inf"))
        attn = torch.softmax(logits, dim=-1)  # (N,H,M,L)

        pooled = torch.matmul(attn, v).transpose(1, 2).reshape(N, M, D)
        pooled = self.out_proj(pooled)
        return pooled, attn.mean(dim=1)  # head-averaged weights, (N,M,L)


class RHLocalEncoder(nn.Module):
    def __init__(
        self,
        rh_input_dim,
        num_clusters=16,
        local_embed_dim=128,
        local_layers=2,
        local_heads=4,
        activation="gelu",
        use_geom_bias=True,
    ):
        super().__init__()
        self.embed = ParT.Embed(rh_input_dim, [local_embed_dim], activation=activation)
        self.blocks = nn.ModuleList(
            [
                ParT.Block(
                    embed_dim=local_embed_dim,
                    num_heads=local_heads,
                    dropout=0,
                    attn_dropout=0,
                    activation_dropout=0,
                    activation=activation,
                )
                for _ in range(local_layers)
            ]
        )
        self.use_geom_bias = use_geom_bias
        if use_geom_bias:
            # softplus(-10) ~= 4.5e-5: effectively zero at init, so training
            # starts as if the bias were absent (same pattern as v2's
            # type_bias / diag_embed).
            self.geom_logscale = nn.Parameter(torch.full((local_heads,), -10.0))
        self.pool = RHPool(local_embed_dim, num_clusters, num_heads=local_heads)
        self.local_heads = local_heads
        self.local_embed_dim = local_embed_dim

    def _geom_bias(self, rh_v, valid, N, L):
        # rh_v channels: 8=i1 (ieta/ix), 9=i2 (iphi/iy), 10=region (+-1, 0=padding).
        # `valid`: (N, L) bool, True = real rechit (not padding).
        #
        # region==0 marks padding here (every real token in this encoder is a
        # rechit, so "different region" only ever happens against a padded
        # slot). Without the `valid` gate, a padded token's own diagonal
        # entry also fails `region_i == region_i != 0` and gets the full
        # out-of-region penalty -- unlike a real token, whose diagonal is
        # always `dist=0` regardless of scale. That gave a padded query row
        # with zero finite softmax entries once `geom_logscale` grew large
        # enough under AMP, i.e. `0/0` = NaN that then poisoned every shared
        # BatchNorm downstream. Zeroing the bias for any pair touching
        # padding removes the failure mode structurally: a real token's
        # self-entry is always finite, so its row can never go all -inf.
        i1 = rh_v[:, 8, :]  # (N, L)
        i2 = rh_v[:, 9, :]
        region = rh_v[:, 10, :]
        di1 = i1.unsqueeze(2) - i1.unsqueeze(1)
        di2 = i2.unsqueeze(2) - i2.unsqueeze(1)
        same_region = (region.unsqueeze(2) == region.unsqueeze(1)) & (region.unsqueeze(2) != 0)
        dist = torch.sqrt(di1 * di1 + di2 * di2 + 1e-6)
        dist = torch.where(same_region, dist, torch.full_like(dist, 50.0))
        valid_pair = (valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1)  # (N,1,L,L)
        scale = F.softplus(self.geom_logscale).view(1, self.local_heads, 1, 1)
        bias = -scale * dist.unsqueeze(1)  # (N, H, L, L)
        return bias * valid_pair.to(bias.dtype)

    def forward(self, rh_x, rh_v, rh_mask):
        # rh_x: (N, C, L); rh_v: (N, V_DIM_RH, L); rh_mask: (N, 1, L)
        N, _, L = rh_x.shape
        key_padding_mask = rh_mask[:, 0, :] < 0.5  # True = padded

        attn_mask = self._geom_bias(rh_v, ~key_padding_mask, N, L) if self.use_geom_bias else None
        if attn_mask is not None:
            attn_mask = attn_mask.expand(N, self.local_heads, L, L)

        x = self.embed(rh_x)  # (N, L, local_embed_dim)
        for block in self.blocks:
            x = block(x, padding_mask=key_padding_mask, attn_mask=attn_mask)

        pooled_x, attn_w = self.pool(x, key_padding_mask)  # (N,M,D), (N,M,L)
        pooled_v = torch.matmul(attn_w, rh_v.transpose(1, 2)).transpose(1, 2)  # (N, V_DIM_RH, M)
        return pooled_x, pooled_v


class ParticleTransformerTaggerElectronV3(nn.Module):
    """Same interface as `ParticleTransformerTaggerElectronV2` (same forward
    signature, same v2 data yaml), except the rechit branch goes through
    `RHLocalEncoder` before joining the main sequence."""

    TYPE_IDS = V2.ParticleTransformerTaggerElectronV2.TYPE_IDS

    def __init__(
        self,
        pf_input_dim,
        sv_input_dim,
        lt_input_dim,
        rh_input_dim,
        lepton_input_dim,
        num_classes=None,
        # rechit local-encoder configuration
        rh_num_clusters=16,
        rh_local_embed_dim=128,
        rh_local_layers=2,
        rh_local_heads=4,
        rh_use_geom_bias=True,
        # main-stage configuration, same meaning as v2
        remove_self_pair=True,
        use_pre_activation_pair=True,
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

        self.pf_trimmer = ParT.SequenceTrimmer(enabled=trim and not for_inference)
        self.sv_trimmer = ParT.SequenceTrimmer(enabled=trim and not for_inference)
        self.lt_trimmer = ParT.SequenceTrimmer(enabled=trim and not for_inference)
        self.rh_trimmer = ParT.SequenceTrimmer(enabled=trim and not for_inference)
        self.lepton_trimmer = ParT.SequenceTrimmer(enabled=trim and not for_inference)

        self.pf_embed = ParT.Embed(pf_input_dim, embed_dims, activation=activation)
        self.sv_embed = ParT.Embed(sv_input_dim, embed_dims, activation=activation)
        self.lt_embed = ParT.Embed(lt_input_dim, embed_dims, activation=activation)
        self.lepton_embed = ParT.Embed(lepton_input_dim, embed_dims, activation=activation)

        self.rh_encoder = RHLocalEncoder(
            rh_input_dim,
            num_clusters=rh_num_clusters,
            local_embed_dim=rh_local_embed_dim,
            local_layers=rh_local_layers,
            local_heads=rh_local_heads,
            activation=activation,
            use_geom_bias=rh_use_geom_bias,
        )
        # project cluster tokens to the main embed width, unless they already match
        main_dim = embed_dims[-1]
        self.rh_proj = nn.Identity() if rh_local_embed_dim == main_dim else nn.Linear(rh_local_embed_dim, main_dim)

        self.part = V2.ParticleTransformerV2(
            input_dim=main_dim,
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
        return {"part.cls_token", "part.pair_embed.type_bias.weight"}

    def forward(
        self,
        pf_x, pf_v=None, pf_mask=None,
        lt_x=None, lt_v=None, lt_mask=None,
        sv_x=None, sv_v=None, sv_mask=None,
        rh_x=None, rh_v=None, rh_mask=None,
        lepton_x=None, lepton_v=None, lepton_mask=None,
    ):
        with torch.no_grad():
            pf_x, pf_v, pf_mask, _ = self.pf_trimmer(pf_x, pf_v, pf_mask)
            sv_x, sv_v, sv_mask, _ = self.sv_trimmer(sv_x, sv_v, sv_mask)
            lt_x, lt_v, lt_mask, _ = self.lt_trimmer(lt_x, lt_v, lt_mask)
            rh_x, rh_v, rh_mask, _ = self.rh_trimmer(rh_x, rh_v, rh_mask)
            lepton_x, lepton_v, lepton_mask, _ = self.lepton_trimmer(lepton_x, lepton_v, lepton_mask)

        # rechits: reduce 100-200 tokens down to `rh_num_clusters` tokens first
        rh_cluster_x, rh_cluster_v = self.rh_encoder(rh_x, rh_v, rh_mask)
        rh_cluster_x = self.rh_proj(rh_cluster_x)
        num_clusters = rh_cluster_x.size(1)
        rh_cluster_mask = rh_v.new_ones(rh_v.size(0), 1, num_clusters)

        with torch.no_grad():
            t_pf, t_sv, t_lt, t_rh, t_lep = self.TYPE_IDS
            v = torch.cat(
                [
                    V2.ParticleTransformerTaggerElectronV2._widen(pf_v, t_pf),
                    V2.ParticleTransformerTaggerElectronV2._widen(sv_v, t_sv),
                    V2.ParticleTransformerTaggerElectronV2._widen(lt_v, t_lt),
                    V2.ParticleTransformerTaggerElectronV2._tag(rh_cluster_v, t_rh),
                    V2.ParticleTransformerTaggerElectronV2._widen(lepton_v, t_lep),
                ],
                dim=2,
            )
            mask = torch.cat([pf_mask, sv_mask, lt_mask, rh_cluster_mask, lepton_mask], dim=2)

        pf_x = self.pf_embed(pf_x)
        sv_x = self.sv_embed(sv_x)
        lt_x = self.lt_embed(lt_x)
        lepton_x = self.lepton_embed(lepton_x)
        x = torch.cat([pf_x, sv_x, lt_x, rh_cluster_x, lepton_x], dim=1)

        return self.part(x, v, mask)
