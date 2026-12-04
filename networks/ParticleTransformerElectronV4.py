"""Electron lepton-ID transformer, v4: a cluster encoder for the rechits.

Additive on top of v3 (`ParticleTransformerElectronV3.py`): same tagger, same
data config, same v2 main stage. Only the rechit encoder changes.

The supercluster (SC) is built by CMS from several clusters: the electron's
own shower plus bremsstrahlung photons spread in phi (and, for fakes, pi0
photons and other junk). v3 pools the rechits with 16 learned queries, a soft
grouping the network must discover. v4 uses the physical grouping instead:

    rechits (energy-sorted, up to 50-100)
        |  islands of touching crystals (same region, |di1|<=1, |di2|<=1),
        |  found inside the model by a boolean transitive closure
        |  -> no ntuple or CMSSW-producer change needed
        |
    embed + self-attention ONLY inside each island (crystal-distance bias)
        |
    one token per island for the `num_clusters` islands with the most
    energetic seed crystal, plus one "remainder" token for all other crystals
        |  embedding: attention pooling over the island's crystals
        |  vector:    the island's summed 4-vector, energy-weighted position,
        |             time and crystal index (a real cluster 4-vector, so the
        |             main stage's pair features, e.g. m^2 of two photons,
        |             have their physical meaning)
        |  features:  energy fraction, log energy, crystal count, remainder flag
        |
    pf, sv, lt, [cluster tokens], lepton --> unchanged v2 main stage

Cross-cluster relations (the brem/pi0 geometry) are not cut: they move up one
level and are learned between the cluster tokens in the main stage.

Islands are a simplification of the CMS clusters: PF clustering splits
overlapping showers at local maxima and shares crystals between clusters; an
island merges touching showers into one. The intra-island mask is dense, so it
does not save FLOPs inside the encoder; the saving is the short main-stage
sequence (`num_clusters` + 1 rechit tokens).
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")
V2 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2")
V3 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV3.py"), "ParTElectronV3")

NUM_CLUSTER_FEATS = 4
MASK_VALUE = -1e4  # finite: bf16-safe, and never the only value in a row (see `_attn_bias`)


class ClusterEncoder(nn.Module):
    def __init__(
        self,
        rh_input_dim,
        num_clusters=6,
        local_embed_dim=128,
        local_layers=2,
        local_heads=4,
        activation="gelu",
        use_geom_bias=True,
        closure_steps=7,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.local_heads = local_heads
        self.local_embed_dim = local_embed_dim
        self.closure_steps = closure_steps  # 2**7 = 128 >= longest crystal chain
        self.embed = ParT.Embed(rh_input_dim, [local_embed_dim], activation=activation)
        self.blocks = nn.ModuleList(
            [
                ParT.Block(embed_dim=local_embed_dim, num_heads=local_heads, dropout=0, attn_dropout=0,
                           activation_dropout=0, activation=activation)
                for _ in range(local_layers)
            ]
        )
        self.use_geom_bias = use_geom_bias
        if use_geom_bias:
            self.geom_logscale = nn.Parameter(torch.full((local_heads,), -10.0))  # ~0 at init, as in v3
        self.pool_query = nn.Parameter(torch.randn(local_embed_dim) * 0.02)
        self.pool_norm = nn.LayerNorm(local_embed_dim)
        self.pool_k = nn.Linear(local_embed_dim, local_embed_dim)
        self.pool_v = nn.Linear(local_embed_dim, local_embed_dim)

    def _clusters(self, rh_v, valid):
        """Island membership. Returns `same` (N, L, L), `member` (N, K+1, L)."""
        i1, i2, reg = rh_v[:, 8, :], rh_v[:, 9, :], rh_v[:, 10, :]
        L = rh_v.size(-1)
        ar = torch.arange(L, device=rh_v.device)
        eye = (ar.unsqueeze(0) == ar.unsqueeze(1)).to(rh_v.dtype)
        vp = (valid.unsqueeze(2) & valid.unsqueeze(1)).to(rh_v.dtype)
        touch = (
            ((i1.unsqueeze(2) - i1.unsqueeze(1)).abs() < 1.5)
            & ((i2.unsqueeze(2) - i2.unsqueeze(1)).abs() < 1.5)
            & (reg.unsqueeze(2) == reg.unsqueeze(1))
        ).to(rh_v.dtype)
        same = torch.clamp(touch * vp + eye, max=1.0)
        for _ in range(self.closure_steps):
            same = (torch.matmul(same, same) > 0.5).to(rh_v.dtype)
        # rechits are energy-sorted: a crystal with no earlier crystal in its
        # island is that island's most energetic crystal, its seed
        earlier = (ar.unsqueeze(1) > ar.unsqueeze(0)).to(rh_v.dtype)  # col < row
        is_seed = valid & ((same * earlier).sum(-1) < 0.5)
        rank = torch.cumsum(is_seed.to(torch.int64), dim=1) - 1
        slot = torch.arange(self.num_clusters, device=rh_v.device).view(1, -1, 1)
        pick = ((rank.unsqueeze(1) == slot) & is_seed.unsqueeze(1)).to(rh_v.dtype)  # (N, K, L)
        member = torch.matmul(pick, same) * valid.unsqueeze(1).to(rh_v.dtype)
        rest = (valid & (member.sum(1) < 0.5)).to(rh_v.dtype).unsqueeze(1)
        return same, torch.cat([member, rest], dim=1)

    def _attn_bias(self, rh_v, same, valid):
        """(N, H, L, L) bias: crystal-distance term plus a block mask between
        islands. Zero for every pair touching padding, so a padded query row is
        never fully masked (the v3 NaN lesson)."""
        vp = (valid.unsqueeze(2) & valid.unsqueeze(1)).to(rh_v.dtype)
        bias = MASK_VALUE * (1.0 - same) * vp
        bias = bias.unsqueeze(1)
        if self.use_geom_bias:
            i1, i2 = rh_v[:, 8, :], rh_v[:, 9, :]
            di1 = i1.unsqueeze(2) - i1.unsqueeze(1)
            di2 = i2.unsqueeze(2) - i2.unsqueeze(1)
            dist = torch.sqrt(di1 * di1 + di2 * di2 + 1e-6) * same * vp  # only inside an island
            scale = F.softplus(self.geom_logscale).view(1, self.local_heads, 1, 1)
            bias = bias - scale * dist.unsqueeze(1)
        return bias.expand(-1, self.local_heads, -1, -1)

    def forward(self, rh_x, rh_v, rh_mask):
        # rh_x: (N, C, L); rh_v: (N, 11, L); rh_mask: (N, 1, L)
        valid = rh_mask[:, 0, :] > 0.5
        same, member = self._clusters(rh_v, valid)  # member: (N, K+1, L)

        x = self.embed(rh_x)  # (N, L, D)
        attn_mask = self._attn_bias(rh_v, same, valid)
        for block in self.blocks:
            x = block(x, padding_mask=~valid, attn_mask=attn_mask)

        # attention pooling, one learned query, restricted to each island
        h = self.pool_norm(x)
        score = torch.matmul(self.pool_k(h), self.pool_query) / math.sqrt(self.local_embed_dim)  # (N, L)
        has = member > 0.5
        logits = torch.where(has, score.unsqueeze(1), torch.full_like(member, MASK_VALUE))
        w = torch.softmax(logits, dim=-1) * has.to(x.dtype)  # empty slots -> all zero
        pooled_x = torch.matmul(w, self.pool_v(h))  # (N, K+1, D)

        # physics vector: summed 4-vector, energy-weighted everything else
        e = rh_v[:, 3, :].clamp(min=0) * valid.to(rh_v.dtype)
        we = member * e.unsqueeze(1)  # (N, K+1, L)
        e_k = we.sum(-1)  # (N, K+1)
        p4 = torch.matmul(member, rh_v[:, 0:4, :].transpose(1, 2))  # (N, K+1, 4)
        geo = torch.matmul(we, rh_v[:, 4:6, :].transpose(1, 2)) / e_k.clamp(min=1e-6).unsqueeze(-1)
        wt = we * (rh_v[:, 7, :] > 0).to(rh_v.dtype).unsqueeze(1)  # time only from crystals with valid time
        tim = torch.matmul(wt, rh_v[:, 6:8, :].transpose(1, 2)) / wt.sum(-1).clamp(min=1e-6).unsqueeze(-1)
        idx = torch.matmul(we, rh_v[:, 8:11, :].transpose(1, 2)) / e_k.clamp(min=1e-6).unsqueeze(-1)
        pooled_v = torch.cat([p4, geo, tim, idx], dim=-1).transpose(1, 2)  # (N, 11, K+1)

        e_tot = e_k.sum(-1, keepdim=True).clamp(min=1e-6)
        n_cry = member.sum(-1)
        is_rest = torch.zeros_like(e_k)
        is_rest[:, -1] = 1.0
        feats = torch.stack(
            [torch.log(e_k / e_tot + 1e-6), torch.log(e_k + 1e-3), V2._asinh_nonneg(n_cry / 4.0), is_rest], dim=-1
        )
        token_mask = (n_cry > 0.5).to(rh_v.dtype).unsqueeze(1)  # (N, 1, K+1)
        return pooled_x, pooled_v, feats, token_mask


class ParticleTransformerTaggerElectronV4(V3.ParticleTransformerTaggerElectronV3):
    """v3 tagger with `ClusterEncoder` in place of `RHLocalEncoder`."""

    def __init__(self, rh_input_dim, rh_num_clusters=6, rh_local_embed_dim=128, rh_local_layers=2,
                 rh_local_heads=4, rh_use_geom_bias=True, embed_dims=(128, 512, 128), activation="gelu", **kwargs):
        super().__init__(rh_input_dim=rh_input_dim, rh_num_clusters=rh_num_clusters,
                         rh_local_embed_dim=rh_local_embed_dim, rh_local_layers=rh_local_layers,
                         rh_local_heads=rh_local_heads, rh_use_geom_bias=rh_use_geom_bias,
                         embed_dims=embed_dims, activation=activation, **kwargs)
        self.rh_encoder = ClusterEncoder(
            rh_input_dim, num_clusters=rh_num_clusters, local_embed_dim=rh_local_embed_dim,
            local_layers=rh_local_layers, local_heads=rh_local_heads, activation=activation,
            use_geom_bias=rh_use_geom_bias,
        )
        self.rh_proj = nn.Linear(rh_local_embed_dim + NUM_CLUSTER_FEATS, embed_dims[-1])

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

        cx, cv, cf, cmask = self.rh_encoder(rh_x, rh_v, rh_mask)
        rh_cluster_x = self.rh_proj(torch.cat([cx, cf], dim=-1))

        with torch.no_grad():
            t_pf, t_sv, t_lt, t_rh, t_lep = self.TYPE_IDS
            v = torch.cat(
                [
                    V2.ParticleTransformerTaggerElectronV2._widen(pf_v, t_pf),
                    V2.ParticleTransformerTaggerElectronV2._widen(sv_v, t_sv),
                    V2.ParticleTransformerTaggerElectronV2._widen(lt_v, t_lt),
                    V2.ParticleTransformerTaggerElectronV2._tag(cv, t_rh),
                    V2.ParticleTransformerTaggerElectronV2._widen(lepton_v, t_lep),
                ],
                dim=2,
            )
            mask = torch.cat([pf_mask, sv_mask, lt_mask, cmask, lepton_mask], dim=2)

        x = torch.cat(
            [self.pf_embed(pf_x), self.sv_embed(sv_x), self.lt_embed(lt_x), rh_cluster_x, self.lepton_embed(lepton_x)],
            dim=1,
        )
        return self.part(x, v, mask)
