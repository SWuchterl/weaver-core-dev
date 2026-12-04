"""v5aux with a double-sided crystal-ball pT head (as CMS EGM-22-001), data/electron_ParT_v5auxdscb.yaml.

The pT head gives 6 parameters (mu, log sigma, alpha_L, n_L, alpha_R, n_R) of a DSCB in z = log(gen/reco pT) / REG_SCALE,
trained with its negative log-likelihood (weight 0.1, same per-electron weights as the v5aux pinball). mu is bounded
to |mu| < log 2 (EGM-22-001). For evaluation the head is turned into q16 / q50 / q84 by inverting the DSCB CDF, so the
outputs (reg_q16, reg_q50, reg_q84) and all v5aux plots stay the same. Classes and flip as v5aux.
"""
import math
import os

import torch
import torch.nn.functional as F

from weaver.utils.import_tools import import_module

AUX = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux.py"), "ParT_electron_v5aux_dscb")
V5, C = AUX.V5, AUX.C
NPAR = 6
MU_MAX = math.log(2) / V5.REG_SCALE
V5.NUM_QUANTILES = NPAR  # head width; read when the model is built
V5.CUSTOM_REG_HEAD = True  # 6 DSCB parameters, not 3 quantiles per target


def dscb_params(raw):
    mu = MU_MAX * torch.tanh(raw[:, 0] / MU_MAX)
    ls = raw[:, 1].clamp(-6, 4)
    aL, aR = 0.1 + F.softplus(raw[:, 2]), 0.1 + F.softplus(raw[:, 4])
    nL, nR = 1.05 + F.softplus(raw[:, 3]).clamp(max=50), 1.05 + F.softplus(raw[:, 5]).clamp(max=50)
    return mu, ls, aL, nL, aR, nR


def _log_norm(aL, nL, aR, nR):
    core = math.sqrt(math.pi / 2) * (torch.erf(aL / math.sqrt(2)) + torch.erf(aR / math.sqrt(2)))
    tl = nL / (aL * (nL - 1)) * torch.exp(-aL * aL / 2)
    tr = nR / (aR * (nR - 1)) * torch.exp(-aR * aR / 2)
    return torch.log(core + tl + tr)


def _log_shape(z, aL, nL, aR, nR):
    """log of the unnormalised DSCB in standard units z."""
    zl = torch.minimum(z, -aL)  # keep the unused branch finite
    zr = torch.maximum(z, aR)
    left = nL * torch.log(nL / aL) - aL * aL / 2 - nL * torch.log(nL / aL - aL - zl)
    right = nR * torch.log(nR / aR) - aR * aR / 2 - nR * torch.log(nR / aR - aR + zr)
    return torch.where(z <= -aL, left, torch.where(z >= aR, right, -z * z / 2))


def dscb_nll(t, raw):
    mu, ls, aL, nL, aR, nR = dscb_params(raw)
    z = (t - mu) / torch.exp(ls)
    return -(_log_shape(z, aL, nL, aR, nR) - _log_norm(aL, nL, aR, nR) - ls)


def dscb_quantiles(raw, qs=(0.16, 0.5, 0.84), zmax=40.0, n=4001):
    """Quantiles in units of REG_SCALE by numerical CDF inversion on z in [-zmax, zmax] (tail mass outside is
    added to the end bins, so the CDF ends at 1)."""
    mu, ls, aL, nL, aR, nR = dscb_params(raw.float())
    z = torch.linspace(-zmax, zmax, n, device=raw.device)
    lp = _log_shape(z[None, :], aL[:, None], nL[:, None], aR[:, None], nR[:, None]) - _log_norm(aL, nL, aR, nR)[:, None]
    cdf = torch.cumsum(torch.exp(lp), 1) * (z[1] - z[0])
    cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
    q = torch.stack([z[(cdf < p).sum(1).clamp(max=n - 1)] for p in qs], 1)  # = searchsorted, which ONNX opset 15 lacks
    return mu[:, None] + torch.exp(ls)[:, None] * q


def aux_postprocess(out, num_classes):
    Cn = num_classes
    q = dscb_quantiles(out[:, Cn + 1:])
    return torch.cat([torch.softmax(out[:, :Cn], dim=1), torch.sigmoid(out[:, Cn:Cn + 1]), q * V5.REG_SCALE], dim=1)


def _losses(out, y):
    out = out.float()
    ce = F.cross_entropy(out[:, :C], y["_label_"])
    fl = y["flip_label"]
    m = (fl >= 0).float()
    nf = m.sum()
    bce = (F.binary_cross_entropy_with_logits(out[:, C], fl.clamp(min=0), reduction="none") * m).sum() / nf.clamp(min=1)
    w = y["reg_weight"]
    nll = dscb_nll(y["reg_target"] / V5.REG_SCALE, out[:, C + 1:])
    reg = (torch.where(w > 0, nll, torch.zeros_like(nll)) * w).sum() / w.sum().clamp(min=1e-6)
    return ce + AUX.W_FLIP * bce + AUX.W_REG * reg, ce, bce, reg, nf, (w > 0).sum()


V5.aux_postprocess = aux_postprocess
AUX._losses = _losses
get_model, get_loss, get_train_fn, get_evaluate_fn = AUX.get_model, AUX.get_loss, AUX.get_train_fn, AUX.get_evaluate_fn


if __name__ == "__main__":
    torch.manual_seed(0)
    raw = torch.randn(64, NPAR)
    raw[:, 3] = raw[:, 5] = 2.0  # n ~ 3.2, so the cut at |z| = 2000 loses < 1e-6 (heavier tails: integral beyond the grid)
    mu, ls, aL, nL, aR, nR = dscb_params(raw)
    z = torch.linspace(-2000, 2000, 2_000_001, dtype=torch.float64)  # normalisation: integral of the pdf is 1
    for i in range(4):
        a_, b_, c_, d_ = (v[i].double() for v in (aL, nL, aR, nR))
        lp = _log_shape(z, a_, b_, c_, d_) - _log_norm(a_, b_, c_, d_)
        tot = torch.exp(lp).sum() * (z[1] - z[0])
        assert abs(tot - 1) < 1e-3, (i, float(tot))
    # Gaussian limit: large alpha -> quantiles mu +- sigma
    g = torch.zeros(1, NPAR); g[0, 1] = 0.0; g[0, 2] = g[0, 4] = 20.0; g[0, 3] = g[0, 5] = 5.0
    q = dscb_quantiles(g)[0]
    assert abs(q[1]) < 0.03 and abs(q[0] + 1) < 0.03 and abs(q[2] - 1) < 0.03, q
    t = torch.randn(64, requires_grad=False)
    raw.requires_grad_(True)
    l = dscb_nll(t, raw).mean(); l.backward()
    assert torch.isfinite(l) and torch.isfinite(raw.grad).all()
    assert (dscb_params(torch.full((1, NPAR), 1e4))[0].abs() <= MU_MAX).all()
    print("ok", float(l), q.tolist())
