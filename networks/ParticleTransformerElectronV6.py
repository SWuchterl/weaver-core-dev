"""Electron lepton-ID transformer, v6 = option C: one joint calorimeter encoder.

v5 encodes ECAL, HCAL and ES hits in separate encoders; the showers meet only as
objects in the main stage. S puts all hits into the main stage (strong for the
background type, ~4x training cost). v6 lets all hits meet in a small encoder:

    RH, RHO, HH, ES --embed 64 + detector type--> concat --2 x self-attn (pair bias)--> hit emb
    one decoder, queries CL + halo + HCAL + ESC, keys = hit emb + lepton --> v5 tokens

The main stage, the token types and the inputs are those of v5 (same data config).
Links stay a soft bias. Every query sees the always-valid lepton key.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaver.utils.import_tools import import_module

V5 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV5.py"), "ParTElectronV5")
V2, Attn, InEmbed, HitEncoder = V5.V2, V5.Attn, V5.InEmbed, V5.HitEncoder
_dist, _keymask, CRYSTAL, TOWER = V5._dist, V5._keymask, V5.CRYSTAL, V5.TOWER
D_RH, D_RHO, D_HH, D_ES = range(4)
N_GEO = 7 + 8  # 7 geometry features + one-hot detector of hit i and of hit j


class ParticleTransformerTaggerElectronV6(V5.ParticleTransformerTaggerElectronV5):
    def __init__(self, hh_input_dim, es_input_dim, esc_input_dim, ecal_dim=64, ecal_heads=4, ecal_layers=2,
                 ecal_dec_layers=2, embed_dims=(192, 256, 192), n_out=1, **kwargs):
        assert n_out == 1, "v6 has one token per parent object"
        super().__init__(hh_input_dim=hh_input_dim, es_input_dim=es_input_dim, esc_input_dim=esc_input_dim,
                         ecal_dim=ecal_dim, ecal_heads=ecal_heads, ecal_layers=ecal_layers, ecal_dec_layers=ecal_dec_layers,
                         embed_dims=embed_dims, use_ecal_encoder=True, use_hcal=False, use_es=False, **kwargs)
        main, d = embed_dims[-1], ecal_dim
        self.use_joint = True
        self.hh_in = InEmbed(hh_input_dim, d)
        self.es_in = InEmbed(es_input_dim, d)
        self.esc_in = InEmbed(esc_input_dim, d)
        self.det_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        self.ecal_enc = HitEncoder(d, d, ecal_heads, ecal_layers, n_geo=N_GEO)
        self.hcal_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        # member CL, CL distance (crystals), halo <- unlinked crystal, CL-HH distance (towers), HCAL <- HH, member ESC
        self.ecal_w = nn.Parameter(torch.tensor([2.0, 0.3, 1.0, 0.5, 1.0, 2.0]))
        self.hcal_proj = nn.Linear(d + 1, main)  # + "HH present" flag
        self.esc_proj = nn.Linear(d, main)
        self.cl_proj = nn.Linear(d, main)

    def _joint(self, cl_x, cl_v, cl_m, rh_x, rh_v, rh_m, rho_x, rho_v, rho_m, hh_x, hh_v, hh_m,
               es_x, es_v, es_m, esc_x, esc_v, esc_m, lep_h):
        N = cl_x.size(0)
        hh_valid = hh_m[:, 0] > 0.5
        if self.training and self.hh_dropout > 0:
            hh_valid = hh_valid & (torch.rand(N, 1, device=hh_valid.device) > self.hh_dropout)
        parts = [(self.rh_in(rh_x), rh_v, rh_m[:, 0] > 0.5, D_RH), (self.rho_in(rho_x), rho_v, rho_m[:, 0] > 0.5, D_RHO),
                 (self.hh_in(hh_x), hh_v, hh_valid, D_HH), (self.es_in(es_x), es_v, es_m[:, 0] > 0.5, D_ES)]
        x = torch.cat([p[0] + self.det_emb[p[3]] for p in parts], dim=1)
        dt = x.dtype
        valid = torch.cat([p[2] for p in parts], dim=1)
        det = torch.cat([torch.full_like(p[2], p[3], dtype=torch.long) for p in parts], dim=1)  # (N, L)
        # channels 4..7 of every hit layout: eta_rel, phi_rel, then (i1, i2, isBarrel, clIdx) for crystals,
        # (depth) for HH, (plane, clIdx) for ES
        ch = lambda c: torch.cat([p[1][:, c] if p[1].size(1) > c else torch.zeros_like(p[1][:, 0]) for p in parts], dim=1)  # noqa: E731
        eta, phi, a6, a7, a8, a9 = ch(4), ch(5), ch(6), ch(7), ch(8), ch(9)
        is_ecal = det <= D_RHO
        is_hh, is_es = det == D_HH, det == D_ES
        pe = lambda m: (m.unsqueeze(2) & m.unsqueeze(1)).to(dt)  # noqa: E731
        ee, hh, ss = pe(is_ecal), pe(is_hh), pe(is_es)
        same_reg = ((a8.unsqueeze(2) == a8.unsqueeze(1)).to(dt)) * ee
        cl_e = torch.where(is_ecal, a9, -torch.ones_like(a9))
        cl_s = torch.where(is_es, a7, -torch.ones_like(a7))
        same = lambda c: ((c.unsqueeze(2) == c.unsqueeze(1)) & (c.unsqueeze(2) >= 0)).to(dt)  # noqa: E731
        onehot = F.one_hot(det, 4).to(dt)
        L = x.size(1)
        geo = torch.cat([torch.stack([
            V2._asinh_nonneg(_dist(eta, phi, eta, phi, CRYSTAL)),
            V2._asinh_nonneg((a6.unsqueeze(2) - a6.unsqueeze(1)).abs()) * same_reg,
            V2._asinh_nonneg((a7.unsqueeze(2) - a7.unsqueeze(1)).abs()) * same_reg,
            same_reg, same(cl_e), same(cl_s),
            (a6.unsqueeze(2) - a6.unsqueeze(1)).abs() * hh], dim=-1),
            onehot.unsqueeze(2).expand(-1, -1, L, -1), onehot.unsqueeze(1).expand(-1, L, -1, -1)], dim=-1)
        h = self.ecal_enc(x, geo, valid)

        # one decoder: queries CL (K) + halo + HCAL + ESC (Ke); keys = hits + lepton
        K, Ke = cl_x.size(2), esc_x.size(2)
        q = torch.cat([self.cl_in(cl_x), self.halo_q.expand(N, -1, -1), self.hcal_q.expand(N, -1, -1), self.esc_in(esc_x)], dim=1)
        kv = torch.cat([h, self.lep_key(lep_h)], dim=1)
        w = self.ecal_w
        ar = lambda n: torch.arange(n, device=x.device, dtype=a9.dtype).view(1, n, 1)  # noqa: E731
        f_e, f_h = is_ecal.to(dt).unsqueeze(1), is_hh.to(dt).unsqueeze(1)
        b_cl = (w[0] * (cl_e.unsqueeze(1) == ar(K)).to(dt)
                - F.softplus(w[1]) * V2._asinh_nonneg(_dist(cl_v[:, 4], cl_v[:, 5], eta, phi, CRYSTAL)) * f_e
                - F.softplus(w[3]) * _dist(cl_v[:, 4], cl_v[:, 5], eta, phi, TOWER) * f_h)
        b_halo = w[2] * (f_e * (cl_e < 0).to(dt).unsqueeze(1))
        b_hcal = w[4] * f_h
        b_esc = w[5] * (cl_s.unsqueeze(1) == ar(Ke)).to(dt)
        b = torch.cat([b_cl, b_halo, b_hcal, b_esc], dim=1)
        b = torch.cat([b, b.new_zeros(N, b.size(1), 1)], dim=2).unsqueeze(1)  # lepton key: 0
        b = b + _keymask(torch.cat([valid, torch.ones_like(valid[:, :1])], dim=1))
        one = torch.ones_like(valid[:, :1])
        qvalid = torch.cat([cl_m[:, 0] > 0.5, one, one, esc_m[:, 0] > 0.5], dim=1)
        for dec, slf in zip(self.ecal_dec, self.ecal_self):
            q = dec(q, kv, bias=b)
            q = slf(q, bias=_keymask(qvalid))

        # halo and HCAL 4-vectors as in v5
        sel = ((cl_e < 0) & valid & is_ecal).to(dt).unsqueeze(1)
        v = torch.cat([rh_v[:, :6], rho_v[:, :6], hh_v[:, :6], es_v[:, :6]], dim=2)
        p4 = (v[:, :4] * sel).sum(-1, keepdim=True)
        pos = (v[:, 4:6] * v[:, 3:4] * sel).sum(-1, keepdim=True) / p4[:, 3:4].clamp(min=1e-6)
        halo_v, halo_m = torch.cat([p4, pos], dim=1), (p4[:, 3:4] > 1e-3).to(dt)
        hcal_p4 = (hh_v[:, :4] * hh_valid.unsqueeze(1).to(dt)).sum(-1, keepdim=True)
        hcal_v = torch.cat([hcal_p4, torch.zeros_like(hcal_p4[:, :2])], dim=1)
        present = hh_valid.any(-1, keepdim=True).to(dt).unsqueeze(1)  # (N, 1, 1)
        hcal_x = self.hcal_proj(torch.cat([q[:, K + 1:K + 2], present], dim=-1))
        return (self.cl_proj(q[:, :K]), self.halo_proj(q[:, K:K + 1]), halo_v, halo_m,
                hcal_x, hcal_v, present, self.esc_proj(q[:, K + 2:]))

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
            if self.cut:
                cl_x, cl_v, cl_mask = V5._cut(cl_x, cl_v, cl_mask)
                esc_x, esc_v, esc_mask = V5._cut(esc_x, esc_v, esc_mask)
        cl_v, esc_v = V5._massive(cl_v), V5._massive(esc_v)
        es_v = torch.cat([es_v.new_zeros(es_v.size(0), 4, es_v.size(2)), es_v], dim=1)  # plane, clIdx at 6, 7
        lep_h = self.lep_embed(lepton_x)
        cl_t, halo_t, halo_v, halo_m, hcal_t, hcal_v, hcal_m, esc_t = self._joint(
            cl_x, cl_v, cl_mask, rh_x, rh_v, rh_mask, rho_x, rho_v, rho_mask, hh_x, hh_v, hh_mask,
            es_x, es_v, es_mask, esc_x, esc_v, esc_mask, lep_h)
        vec = self._vec
        x = torch.cat([self.cpf_embed(cpf_x), self.npf_embed(npf_x), self.sv_embed(sv_x), self.lt_embed(lt_x),
                       cl_t, halo_t, esc_t, hcal_t, lep_h], dim=1)
        with torch.no_grad():
            v = torch.cat([vec(cpf_v, V5.T_CPF), vec(npf_v, V5.T_NPF), vec(sv_v, V5.T_SV), vec(lt_v, V5.T_LT),
                           vec(cl_v, V5.T_CL), vec(halo_v, V5.T_HALO), vec(esc_v, V5.T_ESC), vec(hcal_v, V5.T_HCAL),
                           vec(lepton_v, V5.T_LEP)], dim=2)
            mask = torch.cat([m.to(x.dtype) for m in (cpf_mask, npf_mask, sv_mask, lt_mask, cl_mask, halo_m,
                                                      esc_mask, hcal_m, lepton_mask)], dim=2)
        return self.part(x, v, mask)
