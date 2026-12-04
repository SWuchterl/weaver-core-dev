"""v5aux3 (networks/ParT_electron_v5aux3.py) as a check: ID only (flip and regression loss weights 0). Same trunk, heads, inputs and data
(data/electron_ParT_v5aux3idonly_pq.yaml = copy of data/electron_ParT_v5aux3_pq.yaml); the unused heads get no gradient."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3idonly")
M.AUX.W_FLIP, M.AUX.W_REG = 0.0, 0.0

get_model, get_loss, get_train_fn, get_evaluate_fn = M.get_model, M.get_loss, M.get_train_fn, M.get_evaluate_fn
