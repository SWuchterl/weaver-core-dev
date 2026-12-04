import os

import torch

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

V5 = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV5.py"), "ParTElectronV5")

GROUPS = ("cpf", "npf", "sv", "lt", "cl", "rh", "rho", "hh", "es", "esc", "lepton")


def get_model(data_config, **kwargs):
    dims = {f"{g}_input_dim": len(data_config.input_dicts[f"{g}_features"]) for g in GROUPS}
    cfg = dict(
        num_classes=len(data_config.label_value),
        **dims,
        use_hcal=True,
        use_es=True,
        hh_dropout=0.3,
        ecal_dim=64,
        ecal_heads=4,
        ecal_layers=2,
        ecal_dec_layers=2,
        sub_dim=32,
        sub_heads=4,
        # main stage = v2-small
        embed_dims=[192, 256, 192],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu",
        remove_self_pair=False,
        trim=True,
        for_inference=False,
    )
    cfg.update(**kwargs)
    _logger.info("Model config: %s" % str(cfg))
    model = V5.ParticleTransformerTaggerElectronV5(**cfg)

    model_info = {
        "input_names": list(data_config.input_names),
        "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        "output_names": ["softmax"],
        "dynamic_axes": {
            # the lepton is always 1 token: a dynamic axis there makes weaver trace it with 2
            **{k: ({0: "N"} if k.startswith("lepton_") else {0: "N", 2: "n_" + k.split("_")[0]}) for k in data_config.input_names},
            **{"softmax": {0: "N"}},
        },
    }
    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
