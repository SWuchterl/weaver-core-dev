"""Electron tagger S (strawman, upper limit): every collection is one token group of a single v2 ParT.

No encoders and no links: CPF, NPF, LT, SV, CL, RH, RHO, HH, ES, ESC and the lepton all enter the v2-small main
stage directly. NPF shares the PF object type (as in v2base); every calorimeter collection has its own type.
HH tokens are masked for leptons below 20 GeV: below that MiniAOD stores HCAL hits only for some electrons, with a
class-dependent rate, so their presence would tell the class.
Inputs: data/electron_ParT_S.yaml (group order cpf, npf, lt, sv, cl, rh, rho, hh, es, esc, lepton).
"""
import os

import torch
import torch.nn as nn

from weaver.utils.import_tools import import_module

ParT = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformer.py"), "ParT")
V2 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2")
V5 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV5.py"), "ParTElectronV5")

# (group, object type); RH and RHO carry the 11 v2 ECAL vector channels, all others 6 kinematic channels
GROUPS = (("cpf", 0), ("npf", 0), ("lt", 2), ("sv", 1), ("cl", 5), ("rh", 3), ("rho", 6), ("hh", 7), ("es", 8),
          ("esc", 9), ("lepton", 4))
ECAL_VEC = ("rh", "rho")
# massless calorimeter 4-vectors get m = 1% of E, as in v5 (ln m^2 of a massless token is rounding noise);
# RH stays massless as in v2base
MASSIVE = ("cl", "rho", "hh", "es", "esc")
HH_MIN_PT = 20.0
EVAL_CHUNK = 512


class ParticleTransformerTaggerElectronS(nn.Module):
    def __init__(self, input_dims, num_classes=None, embed_dims=(192, 256, 192), pair_embed_dims=(64, 64, 64),
                 num_heads=8, num_layers=8, num_cls_layers=2, block_params=None, cls_block_params=None, fc_params=(),
                 activation="gelu", remove_self_pair=False, use_ecal_pairwise=True, use_type_bias=True,
                 use_diag_gate=True, version=3, trim=True, for_inference=False, use_amp=False, compile_model=False,
                 **kwargs):
        super().__init__()
        self.trimmers = nn.ModuleDict({g: ParT.SequenceTrimmer(enabled=trim and not for_inference) for g, _ in GROUPS})
        self.embeds = nn.ModuleDict({g: ParT.Embed(input_dims[g], embed_dims, activation=activation) for g, _ in GROUPS})
        self.part = V2.ParticleTransformerV2(
            input_dim=embed_dims[-1], num_classes=num_classes, num_object_types=max(t for _, t in GROUPS) + 1,
            remove_self_pair=remove_self_pair, use_ecal_pairwise=use_ecal_pairwise, use_type_bias=use_type_bias,
            use_diag_gate=use_diag_gate, embed_dims=[], pair_embed_dims=pair_embed_dims, num_heads=num_heads,
            num_layers=num_layers, num_cls_layers=num_cls_layers, block_params=block_params,
            cls_block_params=cls_block_params, fc_params=fc_params, activation=activation, version=version,
            trim=False, for_inference=for_inference, use_amp=use_amp, compile_model=compile_model,
        )

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"part.cls_token", "part.pair_embed.type_bias.weight"}

    def forward(self, *args):
        assert len(args) == 3 * len(GROUPS), f"expected {3 * len(GROUPS)} input tensors, got {len(args)}"
        if not self.training and args[0].size(0) > EVAL_CHUNK:
            # evaluation of large batches in chunks: the dense pair tensor of 1024 electrons does not fit in memory
            return torch.cat([self.forward(*[x[i:i + EVAL_CHUNK] for x in args])
                              for i in range(0, args[0].size(0), EVAL_CHUNK)])
        lep_v = args[-2]
        lep_pt = torch.sqrt(lep_v[:, 0, 0] ** 2 + lep_v[:, 1, 0] ** 2)
        with torch.no_grad():
            xs, vs, ms = [], [], []
            for i, (g, t) in enumerate(GROUPS):
                x, v, m = args[3 * i], args[3 * i + 1], args[3 * i + 2]
                x, v, m, _ = self.trimmers[g](x, v, m)
                if g == "hh":
                    m = m * (lep_pt > HH_MIN_PT).to(m.dtype).view(-1, 1, 1)
                if g in ECAL_VEC:
                    vs.append(V2.ParticleTransformerTaggerElectronV2._tag(v, t))
                else:
                    v6 = V5._massive(v[:, :6]) if g in MASSIVE else v[:, :6]
                    vs.append(V2.ParticleTransformerTaggerElectronV2._widen(v6, t))
                xs.append(x)
                ms.append(m)
            v = torch.cat(vs, dim=2)
            mask = torch.cat(ms, dim=2)
        x = torch.cat([self.embeds[g](x) for (g, _), x in zip(GROUPS, xs)], dim=1)
        return self.part(x, v, mask)
