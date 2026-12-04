"""Muon v5 + 3 pT regression targets (data/muon_ParT_v5aux3.yaml), no charge-flip output.

Same main stage as the electron v5 (v2-small, object types, pairwise features); tokens: CPF, NPF, SV, LT, lepton
(no calorimeter groups). Output (training): [5 class logits (conversion merged into fake), 3 x 3 quantiles of log(gen pT / Lepton_pt) for the
dressed, bare (after FSR) and pre-FSR gen muon]. Training / evaluation loops and loss as networks/ParT_electron_v5aux.py.
"""
import math
import os

import torch

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

AUX = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux.py"), "ParT_muon_v5aux3")
V5 = AUX.V5
AUX.TARGETS = ("_dressed", "_bare", "_prefsr")
V5.NUM_QUANTILES = 3 * len(AUX.TARGETS)
V5.NUM_FLIP = 0
AUX.CLASSES = ("prompt", "tau", "b", "c", "fake")  # conversion (0.01 % of muons) merged into fake
AUX.C = len(AUX.CLASSES)
AUX.W_REG = 0.1 / len(AUX.TARGETS)  # same total regression weight as the tested v5aux
V5.Q50_MAX = math.log(3)  # pre-FSR: 0.33 % of prompt muons beyond (0.79 % beyond log 2)
GROUPS = ("cpf", "npf", "sv", "lt", "lepton")


class ParticleTransformerTaggerMuonV5(V5.ParticleTransformerTaggerElectronV5):
    def __init__(self, cpf_input_dim, npf_input_dim, sv_input_dim, lt_input_dim, lepton_input_dim, **kwargs):
        super().__init__(cpf_input_dim, npf_input_dim, sv_input_dim, lt_input_dim, lepton_input_dim, 1, 1, 1, 1, 1, 1,
                         use_ecal_encoder=False, use_hcal=False, use_es=False, **kwargs)
        del self.cl_in, self.cl_proj

    def forward(self, cpf_x, cpf_v, cpf_mask, npf_x, npf_v, npf_mask, lt_x, lt_v, lt_mask, sv_x, sv_v, sv_mask,
                lepton_x, lepton_v, lepton_mask):
        with torch.no_grad():
            tr = self.trimmers
            cpf_x, cpf_v, cpf_mask, _ = tr["cpf"](cpf_x, cpf_v, cpf_mask)
            npf_x, npf_v, npf_mask, _ = tr["npf"](npf_x, npf_v, npf_mask)
            sv_x, sv_v, sv_mask, _ = tr["sv"](sv_x, sv_v, sv_mask)
            lt_x, lt_v, lt_mask, _ = tr["lt"](lt_x, lt_v, lt_mask)
        x = torch.cat([self.cpf_embed(cpf_x), self.npf_embed(npf_x), self.sv_embed(sv_x), self.lt_embed(lt_x),
                       self.lep_embed(lepton_x)], dim=1)
        with torch.no_grad():
            v = torch.cat([self._vec(cpf_v, V5.T_CPF), self._vec(npf_v, V5.T_NPF), self._vec(sv_v, V5.T_SV),
                           self._vec(lt_v, V5.T_LT), self._vec(lepton_v, V5.T_LEP)], dim=2)
            mask = torch.cat([m.to(x.dtype) for m in (cpf_mask, npf_mask, sv_mask, lt_mask, lepton_mask)], dim=2)
        out = self.fc(self.part(x, v, mask))
        return V5.aux_postprocess(out, self.num_classes) if self.for_inference else out


def get_model(data_config, **kwargs):
    assert V5.NUM_QUANTILES == len(AUX.QUANTILES) * len(AUX.TARGETS)
    cfg = dict(
        num_classes=AUX.C,
        **{f"{g}_input_dim": len(data_config.input_dicts[f"{g}_features"]) for g in GROUPS},
        # main stage = v2-small, as networks/ParT_electron_v5.py
        embed_dims=[192, 256, 192], pair_embed_dims=[64, 64, 64], num_heads=8, num_layers=8, num_cls_layers=2,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu", remove_self_pair=False, trim=True, for_inference=False, aux_heads=True,
    )
    cfg.update(**kwargs)
    _logger.info("Model config: %s" % str(cfg))
    model = ParticleTransformerTaggerMuonV5(**cfg)
    model_info = {
        "input_names": list(data_config.input_names),
        "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        "output_names": ["output"],
        # the lepton is always 1 token: a dynamic axis there makes weaver trace it with 2
        "dynamic_axes": {**{k: ({0: "N"} if k.startswith("lepton_") else {0: "N", 2: "n_" + k.split("_")[0]})
                            for k in data_config.input_names}, "output": {0: "N"}},
    }
    return model, model_info


get_loss, get_train_fn, get_evaluate_fn = AUX.get_loss, AUX.get_train_fn, AUX.get_evaluate_fn
