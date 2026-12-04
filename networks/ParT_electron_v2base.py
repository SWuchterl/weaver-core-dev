"""v2-small baseline on the new trees (data/electron_ParT_v2base.yaml): ParT_electron_v2 with the v2-small size
(as the old v2small runs: embed 192/256/192, 8 heads, 8 layers) and NPF as a second pf-type token group."""
import os

import torch

from weaver.utils.import_tools import import_module

BASE = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v2.py"), "ParT_electron_v2")


def get_model(data_config, **kwargs):
    small = dict(embed_dims=[192, 256, 192], num_heads=8, num_layers=8,
                 npf_input_dim=len(data_config.input_dicts["npf_features"]))
    assert len(data_config.input_dicts["npf_vectors"]) == BASE.V2.V_DIM_OTHER
    model, model_info = BASE.get_model(data_config, **{**small, **kwargs})
    # the lepton is always 1 token: a dynamic axis there makes weaver trace it with 2
    for k in model_info["dynamic_axes"]:
        if k.startswith("lepton_"):
            model_info["dynamic_axes"][k] = {0: "N"}
    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
