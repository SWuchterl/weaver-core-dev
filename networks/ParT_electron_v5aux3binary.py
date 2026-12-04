"""v5aux3 (networks/ParT_electron_v5aux3.py) as a binary check: 2 classes, prompt + tau (0) against non-prompt = b, c, conversion,
fake (1); flip and regression loss weights 0 (heads stay, no gradient). Same trunk, inputs and data
(data/electron_ParT_v5aux3binary_pq.yaml = data/electron_ParT_v5aux3_pq.yaml with a 2-class _label_). Outputs score_prompt_tau, score_nonprompt."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3binary")
M.AUX.CLASSES = ("prompt_tau", "nonprompt")
M.AUX.C = len(M.AUX.CLASSES)
M.AUX.W_FLIP, M.AUX.W_REG = 0.0, 0.0

get_model, get_loss, get_train_fn, get_evaluate_fn = M.get_model, M.get_loss, M.get_train_fn, M.get_evaluate_fn
