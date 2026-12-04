"""v5aux3 with W_REG = 0: ID + charge flip only. The regression head stays (same model size), its loss weight is 0."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3noreg")
M.AUX.W_REG = 0.0

get_model, get_loss, get_train_fn, get_evaluate_fn = M.get_model, M.get_loss, M.get_train_fn, M.get_evaluate_fn
