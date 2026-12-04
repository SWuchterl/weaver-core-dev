"""Electron lepton-ID transformer, v2 + windowed rechit-rechit pairs.

`ELECTRON_RECHITS_FINDINGS.md` section 7b, Option 7: keep the single-stage
v2 model exactly as it is, except restrict which rechit-rechit pairs
`PairEmbedV2` evaluates. PF, SV, LT and the lepton keep full connectivity;
a rechit-rechit pair is dropped when the two crystals are more than
`rh_window` crystals apart (`max(|d i1|, |d i2|)`), or in different
calorimeter regions.

This is additive: it imports `ParticleTransformerElectronV2.py` unchanged
and overrides only `PairEmbedV2._forward_sparse`.

Why this actually saves compute, unlike a dense attention mask (see
`ParticleTransformerElectronV3.py`'s docstring for that pitfall):
`PairEmbed._forward_sparse` already reduces its pair list with
`pair_mask.nonzero()` before running the expensive per-pair MLP
(`_embed_pairs`, a multi-layer Conv1d+BatchNorm stack) -- only the gathered
pairs are ever passed to that MLP. Shrinking `pair_mask` further for
rechit-rechit pairs therefore shrinks the actual tensor the MLP runs on,
not just which values get zeroed out afterwards.
"""
import os

import torch
import torch.nn as nn

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")
V2 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2")

RH_TYPE_ID = 3  # V2.ParticleTransformerTaggerElectronV2.TYPE_IDS = (pf, sv, lt, rh, lepton)


class PairEmbedV2Windowed(V2.PairEmbedV2):
    def __init__(self, *args, rh_window=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.rh_window = rh_window

    def _forward_sparse(self, x, uu=None, mask=None):
        # x: (batch, V_DIM, seq_len); mask: (batch, 1, seq_len)
        if mask is None or self.rh_window is None:
            return super()._forward_sparse(x, uu=uu, mask=mask)

        batch_size, _, seq_len = x.size()
        pair_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)  # (batch, 1, L, L)

        t = x[:, V2.TYPE_CH, :]
        both_rh = (t.unsqueeze(-1) == RH_TYPE_ID) & (t.unsqueeze(-2) == RH_TYPE_ID)  # (batch, L, L)
        i1, i2, region = x[:, 8, :], x[:, 9, :], x[:, 10, :]
        di1 = (i1.unsqueeze(-1) - i1.unsqueeze(-2)).abs()
        di2 = (i2.unsqueeze(-1) - i2.unsqueeze(-2)).abs()
        same_region = (region.unsqueeze(-1) == region.unsqueeze(-2)) & (region.unsqueeze(-1) != 0)
        in_window = same_region & (di1 <= self.rh_window) & (di2 <= self.rh_window)
        drop = (both_rh & ~in_window).unsqueeze(1)  # (batch, 1, L, L)

        pair_mask = pair_mask * (~drop).to(pair_mask.dtype)

        if self.is_symmetric:
            offset = -1 if self.remove_self_pair else 0
            i0, _, i2_idx, i3_idx = pair_mask.float().tril(offset).nonzero(as_tuple=True)
        else:
            i0, _, i2_idx, i3_idx = pair_mask.nonzero(as_tuple=True)

        xf = self.pairwise_lv_fts(x.unsqueeze(-1), x.unsqueeze(-2))
        xf = xf.permute(0, 2, 3, 1)[i0, i2_idx, i3_idx, :]  # (num_elements, pairwise_lv_dim)
        xf = xf.T.unsqueeze(0)  # (1, pairwise_lv_dim, num_elements)

        elements = self._embed_pairs(xf, None)
        elements = elements.squeeze(0).T  # (num_elements, out_dim)

        y = torch.zeros(batch_size, seq_len, seq_len, self.out_dim, dtype=elements.dtype, device=elements.device)
        y[i0, i2_idx, i3_idx, :] = elements
        if self.is_symmetric:
            y[i0, i3_idx, i2_idx, :] = elements
        y = y.permute(0, 3, 1, 2).contiguous()
        return y


class ParticleTransformerTaggerElectronV2Windowed(V2.ParticleTransformerTaggerElectronV2):
    def __init__(
        self,
        *args,
        rh_window=2,
        use_ecal_pairwise=True,
        use_type_bias=True,
        use_diag_gate=True,
        embed_dims=(128, 512, 128),
        pair_embed_dims=(64, 64, 64),
        num_heads=8,
        remove_self_pair=True,
        use_pre_activation_pair=True,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            use_ecal_pairwise=use_ecal_pairwise,
            use_type_bias=use_type_bias,
            use_diag_gate=use_diag_gate,
            embed_dims=embed_dims,
            pair_embed_dims=pair_embed_dims,
            num_heads=num_heads,
            remove_self_pair=remove_self_pair,
            use_pre_activation_pair=use_pre_activation_pair,
            **kwargs,
        )
        # swap in the windowed pair embedding, reusing the choices the parent
        # already made (same pattern `ParticleTransformerV2.__init__` uses).
        old = self.part.pair_embed
        use_bias = next(m.bias is not None for m in old.modules() if isinstance(m, nn.Conv1d))
        self.part.pair_embed = PairEmbedV2Windowed(
            (*pair_embed_dims, num_heads),
            num_object_types=len(self.TYPE_IDS),
            use_ecal_pairwise=use_ecal_pairwise,
            use_type_bias=use_type_bias,
            use_diag_gate=use_diag_gate,
            remove_self_pair=old.remove_self_pair,
            use_pre_activation_pair=use_pre_activation_pair,
            use_bias=use_bias,
            for_onnx=old.for_onnx,
            sparse_eval=old.sparse_eval,
            rh_window=rh_window,
        )
