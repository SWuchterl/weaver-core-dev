import os

import torch

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

V2 = import_module(
    os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronV2.py"), "ParTElectronV2"
)


def get_model(data_config, **kwargs):
    cfg = dict(
        num_classes=len(data_config.label_value),
        pf_input_dim=len(data_config.input_dicts["pf_features"]),
        rh_input_dim=len(data_config.input_dicts["rh_features"]),
        lepton_input_dim=len(data_config.input_dicts["lepton_features"]),
        # network configurations -- same capacity as the v1 rechit run
        # embed_dims=[192, 256, 192],
        embed_dims=[252, 384, 252],
        pair_embed_dims=[64, 64, 64],
        # num_heads=8,
        num_heads=12,
        # num_layers=8,
        num_layers=12,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu",
        # v1 kept the self pairs; for rechits their `log(eps)` values are extreme
        # outliers that shift the pair BatchNorm statistics, so drop them
        # remove_self_pair=True,
        remove_self_pair=False,
        # misc
        trim=True,
        for_inference=False,
        version=3,
        use_ecal_pairwise=True,
        use_type_bias=True,
        use_diag_gate=True,
    )
    # sv_features/lt_features may be dropped entirely for input ablations (see
    # electron_ParT_unwnone_withRHv2_noSV.yaml / _noLT.yaml); the tagger
    # disables the corresponding branch when its dim is left unset.
    if "sv_features" in data_config.input_dicts:
        cfg["sv_input_dim"] = len(data_config.input_dicts["sv_features"])
    if "lt_features" in data_config.input_dicts:
        cfg["lt_input_dim"] = len(data_config.input_dicts["lt_features"])
    cfg.update(**kwargs)
    _logger.info("Model config: %s" % str(cfg))

    # guard against a config/model mismatch: the vector groups carry the extra
    # calorimeter channels that `pairwise_lv_fts_ecal` reads
    for group, expected in (
        ("pf_vectors", V2.V_DIM_OTHER),
        ("sv_vectors", V2.V_DIM_OTHER),
        ("lt_vectors", V2.V_DIM_OTHER),
        ("lepton_vectors", V2.V_DIM_OTHER),
        ("rh_vectors", V2.V_DIM_RH),
    ):
        if group not in data_config.input_dicts:
            continue
        got = len(data_config.input_dicts[group])
        if got != expected:
            raise RuntimeError(
                f"`{group}` must list {expected} variables for ParT_electron_v2, found {got}. "
                "Use data/electron_ParT_unwnone_withRHv2.yaml."
            )

    model = V2.ParticleTransformerTaggerElectronV2(**cfg)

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
