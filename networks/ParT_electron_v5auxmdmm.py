"""v5aux with an adaptive flip weight (Lagrange-multiplier idea of mdmm, Platt & Barr 1987), data/electron_ParT_v5auxmdmm.yaml.

Loss = CE + lam * flip BCE + 0.1 * pinball, with the constraint "train flip BCE <= FLIP_TARGET".
lam = 1 (as v5aux) until the running flip BCE first goes below the target. Then each step:
log(lam) += ETA * log(bce_ema / FLIP_TARGET), clamped to [LAM_MIN, LAM_MAX]: below the target lam decays
(the flip head stops learning), above it lam grows. bce_ema is all-reduced over the DDP ranks, so all ranks
use the same lam. FLIP_TARGET = v5aux train flip BCE at the epoch of its val flip BCE minimum (epoch 10).
Model, validation, test and export are those of v5aux.
"""
import math
import os

import torch
import torch.distributed as dist

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger

AUX = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux.py"), "ParT_electron_v5aux_mdmm")

FLIP_TARGET = 0.0076
ETA = 2e-4  # ~ x e^(+-0.3) per epoch (6.7k steps) when the BCE is 20 % off the target
EMA = 0.998
LAM_MIN, LAM_MAX = 1e-3, 10.0

state = {"lam": 1.0, "ema": None, "active": False}
_orig_losses = AUX._losses


def update(bce, nf):
    """One controller step from the batch flip BCE and its entry count; returns the new lam."""
    s = torch.stack([bce.detach().float() * nf, nf.float()])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(s)
    if s[1] > 0:
        b = (s[0] / s[1]).item()
        state["ema"] = b if state["ema"] is None else EMA * state["ema"] + (1 - EMA) * b
    if state["ema"] is not None:
        state["active"] |= state["ema"] < FLIP_TARGET
        if state["active"]:
            r = math.log(max(state["ema"], 1e-12) / FLIP_TARGET)
            state["lam"] = min(LAM_MAX, max(LAM_MIN, state["lam"] * math.exp(ETA * r)))
    return state["lam"]


def _losses(out, y):
    _, ce, bce, reg, nf, nr = _orig_losses(out, y)
    lam = update(bce, nf) if torch.is_grad_enabled() else state["lam"]
    AUX.W_FLIP = lam  # also used by the logged total
    return ce + lam * bce + AUX.W_REG * reg, ce, bce, reg, nf, nr


AUX._losses = _losses
get_model, get_loss, get_evaluate_fn = AUX.get_model, AUX.get_loss, AUX.get_evaluate_fn


def train_mdmm(*args, **kwargs):
    AUX.train_aux(*args, **kwargs)
    _logger.info("MDMM flip: lam %.4g, bce_ema %.5f, target %.5f, active %s" % (
        state["lam"], state["ema"] or float("nan"), FLIP_TARGET, state["active"]))


def get_train_fn(data_config, **kwargs):
    return train_mdmm


if __name__ == "__main__":
    one = torch.tensor(100.0)
    for _ in range(10):
        assert update(torch.tensor(0.02), one) == 1.0  # above target before the first crossing: lam fixed
    state["ema"] = None
    for _ in range(2000):
        update(torch.tensor(0.004), one)  # below target: lam decays
    assert state["active"] and state["lam"] < 0.95, state
    lam = state["lam"]
    for _ in range(5000):
        update(torch.tensor(0.02), one)  # above target again: lam grows
    assert state["lam"] > lam, state
    print("ok", state)
