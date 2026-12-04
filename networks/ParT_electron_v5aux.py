"""v5 + 2 auxiliary outputs: charge flip and pT regression (data/electron_ParT_v5aux.yaml).

Model output (training): [6 class logits, 1 flip logit, 3 pT quantiles in units of REG_SCALE].
Loss = CE(classes) + W_FLIP * BCE(flip, codes 1-3 only) + W_REG * pinball(q16, q50, q84; prompt with dressed
gen only, weighted flat in log gen pT). Best epoch = 6-class val accuracy, as for v5.
"""
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger
from weaver.utils.nn.tools import get_autocast_config
from weaver.utils.data.tools import _concat

_dir = os.path.dirname(__file__)
BASE = import_module(os.path.join(_dir, "ParT_electron_v5.py"), "ParT_electron_v5")
V5 = BASE.V5

CLASSES = ("prompt", "tau", "b", "c", "conversion", "fake")
C = len(CLASSES)
QUANTILES = (0.16, 0.5, 0.84)
# regression targets: label suffixes reg_target<t>, reg_weight<t>; output names reg<t>_q16 ... ("" = v5aux names)
TARGETS = ("",)
W_FLIP, W_REG = 1.0, 0.1  # W_REG per target


def get_model(data_config, **kwargs):
    assert V5.NUM_QUANTILES == len(QUANTILES) * len(TARGETS) or getattr(V5, "CUSTOM_REG_HEAD", False)
    model, model_info = BASE.get_model(data_config, **{"num_classes": C, "aux_heads": True, **kwargs})
    model_info["output_names"] = ["output"]
    model_info["dynamic_axes"].pop("softmax")
    model_info["dynamic_axes"]["output"] = {0: "N"}
    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()


def _losses(out, y):
    """Returns (total, ce, bce, pinball) and the per-term entry counts."""
    out = out.float()
    ce = F.cross_entropy(out[:, :C], y["_label_"])
    F_ = V5.NUM_FLIP
    if F_:
        fl = y["flip_label"]
        m = (fl >= 0).float()
        nf = m.sum()
        bce = (F.binary_cross_entropy_with_logits(out[:, C], fl.clamp(min=0), reduction="none") * m).sum() / nf.clamp(min=1)
    else:
        bce = nf = out.new_zeros(())
    tau = out.new_tensor(QUANTILES)
    reg = nr = 0
    for j, t in enumerate(TARGETS):
        w = y["reg_weight" + t]
        d = (y["reg_target" + t] / V5.REG_SCALE).unsqueeze(1) - out[:, C + F_ + 3 * j:C + F_ + 3 * j + 3]
        pin = torch.maximum(tau * d, (tau - 1) * d).mean(1)
        reg = reg + (pin * w).sum() / w.sum().clamp(min=1e-6)
        nr = nr + (w > 0).sum()
    return ce + W_FLIP * bce + W_REG * reg, ce, bce, reg, nf, nr


def _labels(y, dev):
    return {"_label_": y["_label_"].long().to(dev), **{k: v.float().to(dev) for k, v in y.items() if k != "_label_"}}


class _Sums:
    """Running sums for the 3 loss terms, each averaged over its own entries."""

    def __init__(self):
        self.s = defaultdict(float)

    def add(self, n, ce, bce, reg, nf, nr, correct):
        s = self.s
        s["n"] += n
        s["ce"] += ce * n
        s["bce"] += bce * nf
        s["nf"] += nf
        s["reg"] += reg * nr
        s["nr"] += nr
        s["correct"] += correct

    def avg(self):
        s = self.s
        r = dict(ce=s["ce"] / max(s["n"], 1), bce=s["bce"] / max(s["nf"], 1), reg=s["reg"] / max(s["nr"], 1),
                 acc=s["correct"] / max(s["n"], 1))
        r["total"] = r["ce"] + W_FLIP * r["bce"] + W_REG * r["reg"]
        return r


def _fmt(a):
    return "Loss %.5f (CE %.5f, flip BCE %.5f, pT pinball %.5f), Acc %.5f" % (a["total"], a["ce"], a["bce"], a["reg"], a["acc"])


def train_aux(model, loss_func, opt, scheduler, train_loader, dev, epoch, steps_per_epoch=None, grad_scaler=None,
              tb_helper=None, extra_args=None):
    model.train()
    data_config = train_loader.dataset.config
    clip_grad_norm = getattr(opt, "_clip_grad_norm", float("inf"))
    enable_autocast, autocast_dtype = get_autocast_config(extra_args["args"])
    sums, num_batches, grad_norm_max = _Sums(), 0, 0.0
    # LR range test (off by default): V5AUX_LR_RANGE="lo,hi" sets the LR to lo*(hi/lo)**(step/steps_per_epoch) and
    # rank 0 writes "step lr loss ce bce pinball grad_norm" per step to V5AUX_LR_LOG
    lr_range = [float(x) for x in os.environ["V5AUX_LR_RANGE"].split(",")] if os.environ.get("V5AUX_LR_RANGE") else None
    lr_log = open(os.environ.get("V5AUX_LR_LOG", "lr_range.txt"), "w") if lr_range and os.environ.get("RANK", "0") == "0" else None
    start = time.time()
    with tqdm.tqdm(train_loader) as tq:
        for X, y, _ in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            y = _labels(y, dev)
            if tb_helper:
                tb_helper.global_step += 1
            opt.zero_grad()
            with torch.autocast("cuda", enabled=enable_autocast, dtype=autocast_dtype):
                out = model(*inputs)
            loss, ce, bce, reg, nf, nr = _losses(out, y)
            if lr_range:
                lr_now = lr_range[0] * (lr_range[1] / lr_range[0]) ** (num_batches / max(steps_per_epoch - 1, 1))
                for g in opt.param_groups:
                    g["lr"] = lr_now
            if grad_scaler is None:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm).item()
                opt.step()
            else:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm).item()
                grad_scaler.step(opt)
                grad_scaler.update()
            if scheduler and getattr(scheduler, "_update_per_step", False):
                scheduler.step()

            n = out.size(0)
            correct = (out[:, :C].argmax(1) == y["_label_"]).sum().item()
            sums.add(n, ce.item(), bce.item(), reg.item(), nf.item(), nr.item(), correct)
            if lr_log:
                lr_log.write("%d %.4e %.5f %.5f %.5f %.5f %.4f\n" % (num_batches, lr_now, loss.item(), ce.item(), bce.item(), reg.item(), grad_norm))
                lr_log.flush()
            num_batches += 1
            grad_norm_max = max(grad_norm_max, grad_norm)
            a = sums.avg()
            tq.set_postfix({"lr": "%.2e" % (scheduler.get_last_lr()[0] if scheduler else opt.defaults["lr"]),
                            "Loss": "%.5f" % loss.item(), "AvgLoss": "%.5f" % a["total"], "CE": "%.4f" % a["ce"],
                            "BCE": "%.4f" % a["bce"], "Pin": "%.4f" % a["reg"], "AvgAcc": "%.5f" % a["acc"]})
            if tb_helper:
                try:
                    tb_helper.write_scalars([("Loss/train", loss.item(), tb_helper.global_step),
                                             ("LossCE/train", ce.item(), tb_helper.global_step),
                                             ("LossFlip/train", bce.item(), tb_helper.global_step),
                                             ("LossPin/train", reg.item(), tb_helper.global_step),
                                             ("GradNorm/train", grad_norm, tb_helper.global_step)])
                except OSError as e:  # a failed TensorBoard write (EOS FUSE error) must not stop the training
                    _logger.warning("TensorBoard write failed (%s): TensorBoard off for the rest of this epoch" % e)
                    tb_helper = None
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break

    a = sums.avg()
    _logger.info("Processed %d entries in total (avg. speed %.1f entries/s)" % (sums.s["n"], sums.s["n"] / (time.time() - start)))
    _logger.info("Train " + _fmt(a))
    _logger.info("Max Grad Norm: %.5f" % grad_norm_max)
    if dev.type == "cuda":
        _logger.info("Max CUDA memory: %.1f MB" % (torch.cuda.max_memory_allocated(dev) / 1024.0**2))
    if tb_helper:
        tb_helper.write_scalars([("Loss/train (epoch)", a["total"], epoch), ("Acc/train (epoch)", a["acc"], epoch)])
        tb_helper.batch_train_count += num_batches
    if scheduler and not getattr(scheduler, "_update_per_step", False):
        scheduler.step()


def _metrics(scores, labels):
    from sklearn.metrics import roc_auc_score

    lab = labels["_label_"]
    r = {}
    try:
        r["class AUC (one-vs-rest, macro)"] = roc_auc_score(lab, scores[:, :C], multi_class="ovr")
    except ValueError as e:
        r["class AUC"] = str(e)
    F_ = V5.NUM_FLIP
    if F_:
        fl = labels["flip_label"]
        m = fl >= 0
        r["flip: entries / flips"] = "%d / %d" % (m.sum(), (fl[m] == 1).sum())
        if m.any() and 0 < fl[m].sum() < m.sum():
            r["flip AUC"] = roc_auc_score(fl[m], scores[m, C])
            r["flip: mean predicted vs true rate"] = "%.5f vs %.5f" % (scores[m, C].mean(), fl[m].mean())
    for j, tn in enumerate(TARGETS):
        w = labels["reg_weight" + tn]
        m = w > 0
        if m.any():
            t, q = labels["reg_target" + tn][m], scores[m, C + F_ + 3 * j:C + F_ + 3 * j + 3]
            res = t - q[:, 1]
            p16, p50, p84 = np.percentile(res, [16, 50, 84])
            r[f"pT{tn}: entries"] = int(m.sum())
            r[f"pT{tn}: target - q50, median / half 68% width"] = "%.5f / %.5f (target alone: %.5f)" % (
                p50, (p84 - p16) / 2, (np.percentile(t, 84) - np.percentile(t, 16)) / 2)
            r[f"pT{tn}: coverage below q16 / q50 / q84"] = "%.3f / %.3f / %.3f" % tuple((t[:, None] < q).mean(0))
    return r


def evaluate_aux(model, test_loader, dev, epoch, for_training=True, loss_func=None, steps_per_epoch=None,
                 tb_helper=None, extra_args=None):
    """Single process (val/test run on one GPU). Returns 6-class accuracy as the metric."""
    model.eval()
    data_config = test_loader.dataset.config
    enable_autocast, autocast_dtype = get_autocast_config(extra_args["args"])
    sums, num_batches = _Sums(), 0
    scores, labels, observers = [], defaultdict(list), defaultdict(list)
    start = time.time()
    with torch.no_grad(), tqdm.tqdm(test_loader) as tq:
        for X, y, Z in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            y = _labels(y, dev)
            with torch.autocast("cuda", enabled=enable_autocast, dtype=autocast_dtype):
                out = model(*inputs)
            _, ce, bce, reg, nf, nr = _losses(out, y)
            n = out.size(0)
            sums.add(n, ce.item(), bce.item(), reg.item(), nf.item(), nr.item(),
                     (out[:, :C].argmax(1) == y["_label_"]).sum().item())
            scores.append(V5.aux_postprocess(out.float(), C).numpy(force=True))
            for k, v in y.items():
                labels[k].append(v.numpy(force=True))
            if not for_training:
                for k, v in Z.items():
                    observers[k].append(v)
            num_batches += 1
            a = sums.avg()
            tq.set_postfix({"AvgLoss": "%.5f" % a["total"], "AvgAcc": "%.5f" % a["acc"]})
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break

    a = sums.avg()
    _logger.info("Processed %d entries in total (avg. speed %.1f entries/s)" % (sums.s["n"], sums.s["n"] / (time.time() - start)))
    _logger.info("Eval " + _fmt(a))
    scores = np.concatenate(scores)
    labels = {k: np.concatenate(v) for k, v in labels.items()}
    _logger.info("Evaluation metrics: \n%s", "\n".join("    - %s: %s" % kv for kv in _metrics(scores, labels).items()))
    if tb_helper:
        mode = "eval" if for_training else "test"
        tb_helper.write_scalars([("Loss/%s (epoch)" % mode, a["total"], epoch), ("Acc/%s (epoch)" % mode, a["acc"], epoch)])
    if for_training:
        return a["acc"]

    observers = {k: _concat(v) for k, v in observers.items()}
    for i, name in enumerate(CLASSES):
        observers[name] = labels["_label_"] == i
        observers["score_" + name] = scores[:, i]
    F_ = V5.NUM_FLIP
    if F_:
        observers["score_chargeflip"] = scores[:, C]
    for j, t in enumerate(TARGETS):
        for i, q in enumerate(QUANTILES):
            observers["reg%s_q%02d" % (t, round(100 * q))] = scores[:, C + F_ + 3 * j + i]
    labels["_label_"] = labels["_label_"].astype(np.int64)
    # weaver's save_root writes `scores` as one branch "output"; all columns are named observers instead
    return a["acc"], scores[:, 0], labels, observers


def get_train_fn(data_config, **kwargs):
    return train_aux


def get_evaluate_fn(data_config, **kwargs):
    return evaluate_aux
