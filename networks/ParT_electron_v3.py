import os

import torch

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

V2 = import_module(
    os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2"
)
V3 = import_module(
    os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV3.py"), "ParTElectronV3"
)


def get_model(data_config, **kwargs):
    cfg = dict(
        num_classes=len(data_config.label_value),
        pf_input_dim=len(data_config.input_dicts["pf_features"]),
        sv_input_dim=len(data_config.input_dicts["sv_features"]),
        lt_input_dim=len(data_config.input_dicts["lt_features"]),
        rh_input_dim=len(data_config.input_dicts["rh_features"]),
        lepton_input_dim=len(data_config.input_dicts["lepton_features"]),
        # main-stage capacity: matches the already-trained v2 (small dims,
        # same as v1); the currently-running v2 job uses the larger
        # [252,384,252]/12h/12l but has no evaluated AUC yet.
        embed_dims=[192, 256, 192],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu",
        remove_self_pair=False,
        # misc
        trim=True,
        for_inference=False,
        version=3,
        use_ecal_pairwise=True,
        use_type_bias=True,
        use_diag_gate=True,
        # rechit local encoder: 100-200 rechits -> this many cluster tokens
        rh_num_clusters=16,
        rh_local_embed_dim=128,
        rh_local_layers=2,
        rh_local_heads=4,
        rh_use_geom_bias=True,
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
                f"`{group}` must list {expected} variables for ParT_electron_v3, found {got}. "
                "Use data/electron_ParT_unwnone_withRHv2.yaml."
            )

    model = V3.ParticleTransformerTaggerElectronV3(**cfg)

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
