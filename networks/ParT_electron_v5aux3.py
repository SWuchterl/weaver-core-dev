"""v5aux with 3 pT regression targets (data/electron_ParT_v5aux3.yaml): log(gen pT / Lepton_pt) for the dressed,
the bare (after FSR) and the pre-FSR gen lepton, each with q16 / q50 / q84 (pinball) and its own weights.

Output (training): [6 class logits, 1 flip logit, 3 x 3 quantiles]. Outputs: score_*, score_chargeflip,
reg_dressed_q16 ... reg_prefsr_q84. Loss = CE + W_FLIP * BCE + W_REG * (sum of the 3 pinball terms), W_REG = 0.1 / 3; |q50| <= log 3.
"""
import math
import os

from weaver.utils.import_tools import import_module

AUX = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux.py"), "ParT_electron_v5aux3")
AUX.TARGETS = ("_dressed", "_bare", "_prefsr")
AUX.V5.NUM_QUANTILES = 3 * len(AUX.TARGETS)  # head width; read when the model is built
AUX.W_REG = 0.1 / len(AUX.TARGETS)  # same total regression weight as the tested v5aux (classifier unchanged)
AUX.V5.Q50_MAX = math.log(3)  # pre-FSR: 0.22 % of prompt electrons beyond (0.54 % beyond log 2)

get_model, get_loss, get_train_fn, get_evaluate_fn = AUX.get_model, AUX.get_loss, AUX.get_train_fn, AUX.get_evaluate_fn
