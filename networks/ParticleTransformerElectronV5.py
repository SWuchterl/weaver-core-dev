"""Electron lepton-ID transformer, v5: hierarchical calorimeter encoders.

Follows the reconstruction: hits are encoded first (encoder 1, self-attention
over the hits of one detector), then the reconstructed parent objects read
them (encoder 2, cross-attention with the stored links as a soft bias). Only
parent objects enter the v2 main ParT stage.

    RH u RHO crystals --enc1--> crystal emb --enc2 (queries: CL + halo)--> CL tokens, halo token
    HH hits           --enc1--> hit emb     --enc2 (queries: CL + HCAL)--> +HCAL vector per CL, HCAL token
    ES strips         --enc1--> strip emb   --enc2 (queries: ESC)      --> ESC tokens
    CPF, NPF, SV, LT, lepton: direct tokens, as in v2.

Links are a bias, never a hard mask: 95% of RHO crystals and most non-SC
clusters have no link. Every cross-attention has an always-valid key (the
lepton for ECAL, a learned null key for HCAL/ES), so no query row is ever
fully masked (the v3 NaN lesson).

CL and ESC are never shuffled or reordered: `RH_clIdx`, `RHO_clIdx` and
`ES_clIdx` are row positions in them. They are only cut to the batch maximum.

Vector layouts (data config, raw tree branches only):
    cpf/npf/lt/sv/lepton _vectors: px, py, pz, E, eta_rel, phi_rel
    cl/esc_vectors:  px, py, pz, E, eta_rel, phi_rel
    rh/rho_vectors:  px, py, pz, E, eta_rel, phi_rel, i1, i2, isBarrel, clIdx
    hh_vectors:      px, py, pz, E, eta_rel, phi_rel, depth
    es_vectors:      eta_rel, phi_rel, plane, clIdx
"""
import math
import os

import torch
import torch._inductor.config
import torch.nn as nn
import torch.nn.functional as F

# ponytail: torch 2.8 Inductor cannot compile its online-softmax kernel for Attn (bias broadcast:
# "Cannot make_shape_compatible"); process-wide switch, remove after a torch upgrade
torch._inductor.config.online_softmax = False

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")
V2 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2")

MASK_VALUE = -1e4
CRYSTAL = 0.0174  # barrel crystal size in eta and phi
TOWER = 0.087  # HCAL tower size
# main-stage object types
T_CPF, T_NPF, T_SV, T_LT, T_CL, T_HALO, T_ESC, T_HCAL, T_LEP = range(9)
NUM_TYPES = 9
# aux_heads: regression outputs are in units of REG_SCALE (core width of log(gen/reco pT)) during training
REG_SCALE = 0.04
NUM_QUANTILES = 3  # 3 per regression target (q16, q50, q84)
NUM_FLIP = 1  # 0: no charge-flip output (muons)
LOG2 = math.log(2)
Q50_MAX = LOG2  # |q50| limit at inference


def aux_postprocess(out, num_classes):
    """Raw aux output -> class probabilities, flip probability, per target sorted quantiles of log(gen pT / Lepton_pt)."""
    C, F_ = num_classes, NUM_FLIP
    parts = [torch.softmax(out[:, :C], dim=1)] + ([torch.sigmoid(out[:, C:C + 1])] if F_ else [])
    for j in range(C + F_, out.size(1), 3):
        q = torch.sort(out[:, j:j + 3], dim=1).values * REG_SCALE
        # the correction (q50) is limited to a factor 2 (as CMS EGM-22-001); q16 / q84 stay free but ordered
        q50 = q[:, 1:2].clamp(-Q50_MAX, Q50_MAX)
        parts.append(torch.cat([torch.minimum(q[:, :1], q50), q50, torch.maximum(q[:, 2:], q50)], dim=1))
    return torch.cat(parts, dim=1)


class Attn(nn.Module):
    """Pre-LN attention + FFN block. Self-attention when kv is None."""

    def __init__(self, dim, heads, ffn_mult=2, cross=False):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.nq = nn.LayerNorm(dim)
        self.nkv = nn.LayerNorm(dim) if cross else None
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Linear(ffn_mult * dim, dim))

    def forward(self, x, kv=None, bias=None):
        # x: (N, Lq, D); kv: (N, Lk, D); bias: (N, H, Lq, Lk) additive
        N, Lq, D = x.shape
        hq = self.nq(x)
        hkv = hq if kv is None else self.nkv(kv)
        Lk = hkv.size(1)
        q = self.q(hq).view(N, Lq, self.h, self.hd).transpose(1, 2)
        k = self.k(hkv).view(N, Lk, self.h, self.hd).transpose(1, 2)
        v = self.v(hkv).view(N, Lk, self.h, self.hd).transpose(1, 2)
        a = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        if bias is not None:
            a = a + bias
        a = torch.softmax(a, dim=-1)
        x = x + self.o(torch.matmul(a, v).transpose(1, 2).reshape(N, Lq, D))
        return x + self.ffn(x)


class InEmbed(nn.Module):
    """BatchNorm per input channel (inputs may be raw), then an MLP. (N, C, L) -> (N, L, D)."""

    def __init__(self, c, d, hidden=False):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)
        self.mlp = nn.Sequential(nn.Linear(c, d), nn.GELU(), nn.Linear(d, d)) if hidden else nn.Linear(c, d)

    def forward(self, x):
        return self.mlp(self.bn(x).transpose(1, 2))


def _massive(v):
    """Massless (N, 6, L) [px, py, pz, E, ...] -> m = 1% of E."""
    # ponytail: ln(m^2) of one massless token is float rounding noise (the v2 diagonal gate reads it);
    # pair masses are unaffected at this level
    return torch.cat([v[:, :3], v[:, 3:4] * 1.00005, v[:, 4:]], dim=1)


def _keymask(valid):
    """(N, L) bool -> (N, 1, 1, L) additive mask."""
    return (MASK_VALUE * (~valid).to(torch.float32)).view(valid.size(0), 1, 1, -1)


def _dphi(a, b):
    d = a - b
    return torch.atan2(torch.sin(d), torch.cos(d))


def _dist(qe, qp, ke, kp, unit):
    """(N, Lq, Lk) distance in units of `unit`, from (eta_rel, phi_rel)."""
    de = qe.unsqueeze(2) - ke.unsqueeze(1)
    dp = _dphi(qp.unsqueeze(2), kp.unsqueeze(1))
    return torch.sqrt(de * de + dp * dp + 1e-8) / unit


def _cut(x, v, mask):
    """Cut to the longest real sequence in the batch. Keeps the order (row links)."""
    n = int(mask.sum(-1).max().clamp(min=1).item())
    return x[..., :n], v[..., :n], mask[..., :n]


class HitEncoder(nn.Module):
    """Encoder 1: embed + self-attention over hits with a learned geometry bias."""

    def __init__(self, in_dim, dim, heads, layers, n_geo):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.geo = nn.Sequential(nn.Linear(n_geo, 16), nn.GELU(), nn.Linear(16, heads))
        self.blocks = nn.ModuleList([Attn(dim, heads) for _ in range(layers)])
        self.heads = heads

    def forward(self, x, geo, valid):
        # x: (N, L, C); geo: (N, L, L, n_geo); valid: (N, L)
        h = self.embed(x)
        vp = (valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1).to(h.dtype)
        bias = self.geo(geo).permute(0, 3, 1, 2) * vp + _keymask(valid)
        # a padded query row sees only padded keys: un-mask its own diagonal
        eye = torch.eye(h.size(1), device=h.device, dtype=h.dtype).view(1, 1, h.size(1), h.size(1))
        bias = bias - MASK_VALUE * eye * (~valid).to(h.dtype).view(-1, 1, h.size(1), 1)
        for b in self.blocks:
            h = b(h, bias=bias)
        return h


class ParticleTransformerTaggerElectronV5(nn.Module):
    def __init__(
        self,
        cpf_input_dim, npf_input_dim, sv_input_dim, lt_input_dim, lepton_input_dim,
        cl_input_dim, rh_input_dim, rho_input_dim, hh_input_dim, es_input_dim, esc_input_dim,
        num_classes=None,
        use_ecal_encoder=True, use_hcal=True, use_es=True, hh_dropout=0.3, use_cl=True,
        ecal_dim=64, ecal_heads=4, ecal_layers=2, ecal_dec_layers=2,
        sub_dim=32, sub_heads=4,
        embed_dims=(192, 256, 192), pair_embed_dims=(64, 64, 64), num_heads=8, num_layers=8, num_cls_layers=2,
        block_params=None, cls_block_params=None, fc_params=(), activation="gelu",
        remove_self_pair=False, use_ecal_pairwise=True, use_type_bias=True, use_diag_gate=True,
        trim=True, for_inference=False, use_amp=False, aux_heads=False, n_out=1, raw_output=False, **kwargs,
    ):
        super().__init__()
        self.raw_output = raw_output
        # aux_heads: one linear layer -> [num_classes logits, charge-flip logit, NUM_QUANTILES pT quantiles]
        self.aux_heads, self.num_classes, self.for_inference = aux_heads, num_classes, for_inference
        # use_ecal_encoder=False, use_hcal=False, use_es=False: R0 (CL scalars as direct tokens)
        self.use_ecal, self.use_hcal, self.use_es, self.hh_dropout = use_ecal_encoder, use_hcal, use_es, hh_dropout
        self.cut = trim and not for_inference
        # use_cl=False (needs use_ecal_encoder=False): no CL tokens; HCAL keeps only its own query tokens
        assert use_cl or not use_ecal_encoder
        self.use_cl, self.ecal_dim = use_cl, ecal_dim
        # n_out: encoder output tokens per parent object (CL, ESC) and number of halo / HCAL tokens
        self.n_out = n_out
        main = embed_dims[-1]
        self.trimmers = nn.ModuleDict({k: ParT.SequenceTrimmer(enabled=trim and not for_inference)
                                       for k in ("cpf", "npf", "sv", "lt", "rh", "rho", "hh", "es")})
        emb = lambda d: ParT.Embed(d, embed_dims, activation=activation)  # noqa: E731
        self.cpf_embed, self.npf_embed, self.sv_embed = emb(cpf_input_dim), emb(npf_input_dim), emb(sv_input_dim)
        self.lt_embed, self.lep_embed = emb(lt_input_dim), emb(lepton_input_dim)

        if use_cl:
            self.cl_in = InEmbed(cl_input_dim, ecal_dim, hidden=True)
        if use_ecal_encoder:
            # ECAL: crystals (RH u RHO) -> CL + halo
            self.rh_in = InEmbed(rh_input_dim, ecal_dim)
            self.rho_in = InEmbed(rho_input_dim, ecal_dim)
            # geometry per crystal pair: |di1|, |di2|, same region, same cluster, both RH
            self.ecal_enc = HitEncoder(ecal_dim, ecal_dim, ecal_heads, ecal_layers, n_geo=5)
            self.halo_q = nn.Parameter(torch.randn(1, n_out, ecal_dim) * 0.02)
            if n_out > 1:  # learned offset per copy of a CL query
                self.cl_copy = nn.Parameter(torch.randn(1, 1, n_out, ecal_dim) * 0.02)
            self.lep_key = nn.Linear(main, ecal_dim)
            self.ecal_dec = nn.ModuleList([Attn(ecal_dim, ecal_heads, cross=True) for _ in range(ecal_dec_layers)])
            self.ecal_self = nn.ModuleList([Attn(ecal_dim, ecal_heads) for _ in range(ecal_dec_layers)])
            self.ecal_w = nn.Parameter(torch.tensor([2.0, 0.3, 1.0]))  # member, distance, halo<-unlinked
            self.halo_proj = nn.Linear(ecal_dim, main)
        cl_out = ecal_dim

        if use_hcal:
            self.hh_in = InEmbed(hh_input_dim, sub_dim)
            # |ddepth|, distance in towers
            self.hh_enc = HitEncoder(sub_dim, sub_dim, sub_heads, 1, n_geo=2)
            self.hh_q = nn.Linear(ecal_dim, sub_dim)
            self.hcal_q = nn.Parameter(torch.randn(1, n_out, sub_dim) * 0.02)
            self.hh_null = nn.Parameter(torch.randn(1, 1, sub_dim) * 0.02)
            self.hh_dec = Attn(sub_dim, sub_heads, cross=True)
            self.hh_w = nn.Parameter(torch.tensor([0.5]))
            self.hcal_proj = nn.Linear(sub_dim + 1, main)  # + "HH present" flag
            cl_out += sub_dim
        if use_es:
            self.es_in = InEmbed(es_input_dim, sub_dim)
            # same plane, |dstrip-like distance|, same cluster
            self.es_enc = HitEncoder(sub_dim, sub_dim, sub_heads, 1, n_geo=3)
            self.esc_in = InEmbed(esc_input_dim, sub_dim)
            if n_out > 1:
                self.esc_copy = nn.Parameter(torch.randn(1, 1, n_out, sub_dim) * 0.02)
            self.es_null = nn.Parameter(torch.randn(1, 1, sub_dim) * 0.02)
            self.es_dec = Attn(sub_dim, sub_heads, cross=True)
            self.es_w = nn.Parameter(torch.tensor([2.0]))
            self.esc_proj = nn.Linear(sub_dim, main)
        if use_cl:
            self.cl_proj = nn.Linear(cl_out, main)

        self.part = V2.ParticleTransformerV2(
            input_dim=main, num_classes=num_classes, num_object_types=NUM_TYPES,
            remove_self_pair=remove_self_pair, use_ecal_pairwise=use_ecal_pairwise,
            use_type_bias=use_type_bias, use_diag_gate=use_diag_gate,
            embed_dims=[], pair_embed_dims=pair_embed_dims, num_heads=num_heads, num_layers=num_layers,
            num_cls_layers=num_cls_layers, block_params=block_params, cls_block_params=cls_block_params,
            fc_params=None if aux_heads else fc_params, activation=activation, trim=False, for_inference=for_inference,
            use_amp=use_amp,
        )
        if aux_heads:
            assert not fc_params, "aux_heads uses a single linear layer"
            self.fc = nn.Linear(main, num_classes + NUM_FLIP + NUM_QUANTILES)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"part.cls_token", "part.pair_embed.type_bias.weight"}

    @staticmethod
    def _vec(v, t):
        """(N, >=6, L) -> (N, 12, L): 6 kinematic channels, zeros, type channel."""
        z = v.new_zeros(v.size(0), V2.V_DIM_RH - 6, v.size(2))
        return torch.cat([v[:, :6], z, v.new_full((v.size(0), 1, v.size(2)), float(t))], dim=1)

    def _ecal(self, cl_x, cl_v, cl_m, rh_x, rh_v, rh_m, rho_x, rho_v, rho_m, lep_h):
        rh_valid = rh_m[:, 0] > 0.5
        x = torch.cat([self.rh_in(rh_x), self.rho_in(rho_x)], dim=1)
        v = torch.cat([rh_v, rho_v], dim=2)  # (N, 10, Lc)
        valid = torch.cat([rh_valid, rho_m[:, 0] > 0.5], dim=1)
        is_rh = torch.cat([torch.ones_like(rh_valid), torch.zeros_like(rho_m[:, 0] > 0.5)], dim=1).to(x.dtype)
        i1, i2, reg, cl = v[:, 6], v[:, 7], v[:, 8], v[:, 9]
        same_reg = (reg.unsqueeze(2) == reg.unsqueeze(1)).to(x.dtype)
        same_cl = ((cl.unsqueeze(2) == cl.unsqueeze(1)) & (cl.unsqueeze(2) >= 0)).to(x.dtype)
        geo = torch.stack([V2._asinh_nonneg((i1.unsqueeze(2) - i1.unsqueeze(1)).abs()) * same_reg,
                           V2._asinh_nonneg((i2.unsqueeze(2) - i2.unsqueeze(1)).abs()) * same_reg,
                           same_reg, same_cl, is_rh.unsqueeze(2) * is_rh.unsqueeze(1)], dim=-1)
        h = self.ecal_enc(x, geo, valid)

        # queries: CL rows + halo; keys: crystals + lepton
        K, k = cl_x.size(2), self.n_out
        qcl = self.cl_in(cl_x)
        if k > 1:  # k tokens per CL: same crystals, same bias, own learned offset
            qcl = (qcl.unsqueeze(2) + self.cl_copy).reshape(qcl.size(0), K * k, qcl.size(2))
        q = torch.cat([qcl, self.halo_q.expand(h.size(0), -1, -1)], dim=1)
        kv = torch.cat([h, self.lep_key(lep_h)], dim=1)
        member = (cl.unsqueeze(1) == torch.arange(K, device=cl.device, dtype=cl.dtype).view(1, K, 1)).to(x.dtype)
        dist = _dist(cl_v[:, 4], cl_v[:, 5], v[:, 4], v[:, 5], CRYSTAL)  # (N, K, Lc)
        unlinked = (cl < 0).to(x.dtype).unsqueeze(1)  # (N, 1, Lc)
        w = self.ecal_w
        b_cl = w[0] * member - F.softplus(w[1]) * V2._asinh_nonneg(dist)
        b_halo = w[2] * unlinked
        b = torch.cat([b_cl.repeat_interleave(k, dim=1), b_halo.expand(-1, k, -1)], dim=1)
        b = torch.cat([b, b.new_zeros(b.size(0), b.size(1), 1)], dim=2).unsqueeze(1)  # lepton key: 0
        b = b + _keymask(torch.cat([valid, torch.ones_like(valid[:, :1])], dim=1))
        qvalid = torch.cat([(cl_m[:, 0] > 0.5).repeat_interleave(k, dim=1), torch.ones_like(cl_m[:, 0, :1] > 0).expand(-1, k)], dim=1)
        for dec, slf in zip(self.ecal_dec, self.ecal_self):
            q = dec(q, kv, bias=b)
            q = slf(q, bias=_keymask(qvalid))
        # halo 4-vector: sum over unlinked crystals; position energy-weighted
        sel = (unlinked[:, 0] * valid.to(x.dtype)).unsqueeze(1)  # (N, 1, Lc)
        p4 = (v[:, :4] * sel).sum(-1, keepdim=True)
        e = p4[:, 3:4].clamp(min=1e-6)
        pos = (v[:, 4:6] * v[:, 3:4] * sel).sum(-1, keepdim=True) / e
        halo_v = torch.cat([p4, pos], dim=1)  # (N, 6, 1)
        halo_m = (p4[:, 3:4] > 1e-3).to(x.dtype)  # (N, 1, 1)
        return q[:, :K * k], q[:, K * k:], halo_v.repeat(1, 1, k), halo_m.repeat(1, 1, k)

    def _hcal(self, cl_q, cl_v, hh_x, hh_v, hh_m):
        N = cl_q.size(0)
        valid = hh_m[:, 0] > 0.5
        if self.training and self.hh_dropout > 0:
            valid = valid & (torch.rand(N, 1, device=valid.device) > self.hh_dropout)
        present = valid.any(-1, keepdim=True).to(cl_q.dtype)  # (N, 1)
        d = hh_v[:, 6]
        geo = torch.stack([(d.unsqueeze(2) - d.unsqueeze(1)).abs(),
                           _dist(hh_v[:, 4], hh_v[:, 5], hh_v[:, 4], hh_v[:, 5], TOWER)], dim=-1)
        h = self.hh_enc(self.hh_in(hh_x), geo, valid)
        q = torch.cat([self.hh_q(cl_q), self.hcal_q.expand(N, -1, -1)], dim=1)
        kv = torch.cat([h, self.hh_null.expand(N, -1, -1)], dim=1)
        dist = _dist(cl_v[:, 4], cl_v[:, 5], hh_v[:, 4], hh_v[:, 5], TOWER)
        b = -F.softplus(self.hh_w) * dist
        nh = self.hcal_q.size(1)
        b = torch.cat([b, b.new_zeros(N, nh, b.size(2))], dim=1)  # HCAL queries: no distance term
        b = torch.cat([b, b.new_zeros(N, b.size(1), 1)], dim=2).unsqueeze(1)
        b = b + _keymask(torch.cat([valid, torch.ones_like(valid[:, :1])], dim=1))
        q = self.hh_dec(q, kv, bias=b)
        K = cl_q.size(1)
        hcal_p4 = (hh_v[:, :4] * valid.unsqueeze(1).to(cl_q.dtype)).sum(-1, keepdim=True)
        hcal_v = torch.cat([hcal_p4, torch.zeros_like(hcal_p4[:, :2])], dim=1)
        hcal_x = self.hcal_proj(torch.cat([q[:, K:], present.unsqueeze(1).expand(-1, nh, -1)], dim=-1))
        return q[:, :K], hcal_x, hcal_v.repeat(1, 1, nh), present.unsqueeze(1).repeat(1, 1, nh)

    def _es(self, esc_x, esc_v, esc_m, es_x, es_v, es_m):
        N = esc_x.size(0)
        valid = es_m[:, 0] > 0.5
        p, c = es_v[:, 6], es_v[:, 7]
        geo = torch.stack([(p.unsqueeze(2) == p.unsqueeze(1)).to(es_x.dtype),
                           V2._asinh_nonneg(_dist(es_v[:, 4], es_v[:, 5], es_v[:, 4], es_v[:, 5], 0.002)),
                           ((c.unsqueeze(2) == c.unsqueeze(1)) & (c.unsqueeze(2) >= 0)).to(es_x.dtype)], dim=-1)
        h = self.es_enc(self.es_in(es_x), geo, valid)
        K = esc_x.size(2)
        k = self.n_out
        q = self.esc_in(esc_x)
        if k > 1:
            q = (q.unsqueeze(2) + self.esc_copy).reshape(N, K * k, q.size(2))
        kv = torch.cat([h, self.es_null.expand(N, -1, -1)], dim=1)
        member = (c.unsqueeze(1) == torch.arange(K, device=c.device, dtype=c.dtype).view(1, K, 1)).to(es_x.dtype)
        member = member.repeat_interleave(k, dim=1)
        b = torch.cat([self.es_w * member, member.new_zeros(N, K * k, 1)], dim=2).unsqueeze(1)
        b = b + _keymask(torch.cat([valid, torch.ones_like(valid[:, :1])], dim=1))
        return self.esc_proj(self.es_dec(q, kv, bias=b))

    def forward(self, cpf_x, cpf_v, cpf_mask, npf_x, npf_v, npf_mask, lt_x, lt_v, lt_mask, sv_x, sv_v, sv_mask,
                cl_x, cl_v, cl_mask, rh_x, rh_v, rh_mask, rho_x, rho_v, rho_mask,
                hh_x, hh_v, hh_mask, es_x, es_v, es_mask, esc_x, esc_v, esc_mask,
                lepton_x, lepton_v, lepton_mask):
        with torch.no_grad():
            tr = self.trimmers
            cpf_x, cpf_v, cpf_mask, _ = tr["cpf"](cpf_x, cpf_v, cpf_mask)
            npf_x, npf_v, npf_mask, _ = tr["npf"](npf_x, npf_v, npf_mask)
            sv_x, sv_v, sv_mask, _ = tr["sv"](sv_x, sv_v, sv_mask)
            lt_x, lt_v, lt_mask, _ = tr["lt"](lt_x, lt_v, lt_mask)
            rh_x, rh_v, rh_mask, _ = tr["rh"](rh_x, rh_v, rh_mask)
            rho_x, rho_v, rho_mask, _ = tr["rho"](rho_x, rho_v, rho_mask)
            hh_x, hh_v, hh_mask, _ = tr["hh"](hh_x, hh_v, hh_mask)
            es_x, es_v, es_mask, _ = tr["es"](es_x, es_v, es_mask)
            if self.cut:  # parents: order kept, only cut
                cl_x, cl_v, cl_mask = _cut(cl_x, cl_v, cl_mask)
                esc_x, esc_v, esc_mask = _cut(esc_x, esc_v, esc_mask)

        # raw tree layouts -> internal layouts
        cl_v, esc_v = _massive(cl_v), _massive(esc_v)
        es_v = torch.cat([es_v.new_zeros(es_v.size(0), 4, es_v.size(2)), es_v], dim=1)  # plane, clIdx at 6, 7
        lep_h = self.lep_embed(lepton_x)  # (N, 1, D)
        if self.use_ecal:
            cl_q, halo_q, halo_v, halo_m = self._ecal(cl_x, cl_v, cl_mask, rh_x, rh_v, rh_mask, rho_x, rho_v, rho_mask, lep_h)
        elif self.use_cl:
            cl_q = self.cl_in(cl_x)
        else:  # zero CL rows: the HCAL decoder runs with its own queries only
            cl_q, cl_v, cl_mask = lep_h.new_zeros(lep_h.size(0), 0, self.ecal_dim), cl_v[:, :, :0], cl_mask[:, :, :0]
        toks = [self.cpf_embed(cpf_x), self.npf_embed(npf_x), self.sv_embed(sv_x), self.lt_embed(lt_x)]
        vecs = [self._vec(cpf_v, T_CPF), self._vec(npf_v, T_NPF), self._vec(sv_v, T_SV), self._vec(lt_v, T_LT)]
        masks = [cpf_mask, npf_mask, sv_mask, lt_mask]
        k = self.n_out if self.use_ecal else 1
        cl_tv, cl_tm = (cl_v.repeat_interleave(k, dim=2), cl_mask.repeat_interleave(k, dim=2)) if k > 1 else (cl_v, cl_mask)
        cl_feat = [cl_q]
        extra = []
        if self.use_hcal:
            hq, hcal_x, hcal_v, hcal_m = self._hcal(cl_q, cl_tv, hh_x, hh_v, hh_mask)
            cl_feat.append(hq)
            extra.append((hcal_x, self._vec(hcal_v, T_HCAL), hcal_m))
        if self.use_cl:
            toks.append(self.cl_proj(torch.cat(cl_feat, dim=-1)))
            vecs.append(self._vec(cl_tv, T_CL))
            masks.append(cl_tm)
        if self.use_ecal:
            toks.append(self.halo_proj(halo_q))
            vecs.append(self._vec(halo_v, T_HALO))
            masks.append(halo_m)
        if self.use_es:
            toks.append(self._es(esc_x, esc_v, esc_mask, es_x, es_v, es_mask))
            ke = self.n_out
            vecs.append(self._vec(esc_v.repeat_interleave(ke, dim=2) if ke > 1 else esc_v, T_ESC))
            masks.append(esc_mask.repeat_interleave(ke, dim=2) if ke > 1 else esc_mask)
        for x, v, m in extra:
            toks.append(x)
            vecs.append(v)
            masks.append(m)
        toks.append(lep_h)
        vecs.append(self._vec(lepton_v, T_LEP))
        masks.append(lepton_mask)
        x = torch.cat(toks, dim=1)
        with torch.no_grad():
            v = torch.cat(vecs, dim=2)
            mask = torch.cat([m.to(x.dtype) for m in masks], dim=2)
        if not self.aux_heads:
            return self.part(x, v, mask)
        out = self.fc(self.part(x, v, mask))
        if not self.for_inference:
            return out
        processed = aux_postprocess(out, self.num_classes)
        return (processed, out) if self.raw_output else processed
