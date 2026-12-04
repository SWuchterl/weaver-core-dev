"""Train (rank 0) and validation loss per epoch from the weaver logs of a v5aux / v5aux3 run.
    python plots_electron/v5aux3_full1/plot_training_curves.py logs/<prefix> plots_electron/v5aux3_full1
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import mplhep as hep

LOGDIR, OUT = sys.argv[1], sys.argv[2]
PAT = re.compile(r"(Train|Eval) Loss ([\d.]+) \(CE ([\d.]+), flip BCE ([\d.]+), pT pinball ([\d.]+)\), Acc ([\d.]+)")


def read(path, kind):
    rows = []
    for line in open(path, errors="ignore"):
        m = PAT.search(line)
        if m and m.group(1) == kind:
            rows.append([float(x) for x in m.groups()[1:]])
    return rows


train = read(os.path.join(LOGDIR, "train.log.000"), "Train")
val = read(os.path.join(LOGDIR, "val.log"), "Eval")
names = ["Total loss", "Classification CE", "Charge-flip BCE", "pT pinball (sum of targets)", "6-class accuracy"]
hep.style.use("CMS")
fig, axs = plt.subplots(2, 3, figsize=(24, 13))
for j, (ax, name) in enumerate(zip(axs.flat, names)):
    ax.plot(range(len(train)), [r[j] for r in train], "o-", color="#5790fc", lw=2, ms=5, label="train (rank 0, average over the epoch)")
    ax.plot(range(len(val)), [r[j] for r in val], "s-", color="#e42536", lw=2, ms=5, label="validation (1 M electrons, a different sample each epoch)")
    ax.set_xlabel("Epoch", fontsize=18)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel(name, fontsize=18)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=13, frameon=False, loc="lower right" if j == 4 else "upper right")
    ax.text(0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, fontsize=15, fontstyle="italic", va="bottom")
    ax.text(1, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, fontsize=15, ha="right", va="bottom")
# learning rate at the end of each epoch, from the progress lines of the nohup log (optional 3rd argument)
lr = {}
if len(sys.argv) > 3:
    ep = None
    for line in open(sys.argv[3], errors="ignore"):
        m = re.search(r"Epoch #(\d+) training", line)
        if m:
            ep = int(m.group(1))
        v = re.findall(r"lr=([\d.e+-]+)", line)
        if v and ep is not None:
            lr[ep] = float(v[-1])
ax = axs.flat[5]
if lr:
    ax.plot(sorted(lr), [lr[k] for k in sorted(lr)], "o-", color="#964a8b", lw=2, ms=5)
    ax.set_xlabel("Epoch", fontsize=18)
    ax.set_ylabel("Learning rate (end of epoch)", fontsize=18)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
else:
    ax.axis("off")
fig.tight_layout()
fig.text(0.0, -0.005, f"Run: {os.path.basename(LOGDIR.rstrip('/'))}; {len(train)} train / {len(val)} validation epochs. Train: average over the epoch "
         "on rank 0 (within one pass over the files each electron is used once; a restart starts a new random pass, so after it some electrons can come again). Validation: 1 M electrons from the validation range (entries "
         "0.8-1.0 of each file, event % 10 < 9), a different 1 M sample in each epoch, so epoch-to-epoch changes are mostly sample noise.\n"
         "Loss = CE (6 classes) + flip BCE + 0.1/3 x pinball (sum over the 3 pT targets, q16/q50/q84). Learning rate: warmup over 5 % of the steps, "
         "then cosine; a restart (autorecover) shifts the schedule by 1 epoch (flat step in the LR curve). full1: restart after epoch 18; from epoch 19 the "
         "file list has 98 423 instead of 89 650 files (the production added files).", ha="left", va="top", fontsize=12,
         color="#333333", wrap=True)
os.makedirs(OUT, exist_ok=True)
for e in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"training_curves.{e}"), dpi=110, bbox_inches="tight")
for i, (t, v) in enumerate(zip(train, val)):
    print(f"epoch {i:2d}: train {t[0]:.5f}  val {v[0]:.5f} (CE {v[1]:.5f}, BCE {v[2]:.5f}, pinball {v[3]:.5f}, acc {v[4]:.5f})")
