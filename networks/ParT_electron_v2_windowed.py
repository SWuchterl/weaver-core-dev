import os

import torch

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

V2 = import_module(
    os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2"
)
V2W = import_module(
    os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2Windowed.py"), "ParTElectronV2Windowed"
)


def get_model(data_config, **kwargs):
    cfg = dict(
        num_classes=len(data_config.label_value),
        pf_input_dim=len(data_config.input_dicts["pf_features"]),
        sv_input_dim=len(data_config.input_dicts["sv_features"]),
        lt_input_dim=len(data_config.input_dicts["lt_features"]),
        rh_input_dim=len(data_config.input_dicts["rh_features"]),
        lepton_input_dim=len(data_config.input_dicts["lepton_features"]),
        # same capacity as v2, so the two are comparable
        embed_dims=[252, 384, 252],
        pair_embed_dims=[64, 64, 64],
        num_heads=12,
        num_layers=12,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu",
        remove_self_pair=False,
        trim=True,
        for_inference=False,
        version=3,
        use_ecal_pairwise=True,
        use_type_bias=True,
        use_diag_gate=True,
        # Option 7: rechit-rechit pairs beyond this many crystals apart
        # (max(|d i1|, |d i2|)) are dropped from the pair MLP entirely
        rh_window=2,
    )
    cfg.update(**kwargs)
    _logger.info("Model config: %s" % str(cfg))

    for group, expected in (
        ("pf_vectors", V2.V_DIM_OTHER),
        ("sv_vectors", V2.V_DIM_OTHER),
        ("lt_vectors", V2.V_DIM_OTHER),
        ("lepton_vectors", V2.V_DIM_OTHER),
        ("rh_vectors", V2.V_DIM_RH),
    ):
        got = len(data_config.input_dicts[group])
        if got != expected:
            raise RuntimeError(
                f"`{group}` must list {expected} variables for ParT_electron_v2_windowed, found {got}. "
                "Use data/electron_ParT_unwnone_withRHv2.yaml."
            )

    model = V2W.ParticleTransformerTaggerElectronV2Windowed(**cfg)

    model_info = {
        "input_names": list(data_config.input_names),
        "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        "output_names": ["softmax"],
        "dynamic_axes": {
            **{k: {0: "N", 2: "n_" + k.split("_")[0]} for k in data_config.input_names},
            **{"softmax": {0: "N"}},
        },
    }

    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
