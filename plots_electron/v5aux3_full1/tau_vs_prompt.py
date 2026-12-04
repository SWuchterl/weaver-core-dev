"""ROC tau electrons (signal) against prompt electrons (background), 30 < pT < 250 GeV, |eta| < 2.5, DY + TT test files.
Discriminant: score_tau / (score_tau + score_prompt). References: |SIP3D significance| and |dxy|.
Run from the repo root:  python plots_electron/v5aux3_full1/tau_vs_prompt.py"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

P = "predict/electron_ParT_{}.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.{}/epoch39"
MODELS = {"v5aux3 full (ID + flip + pT)": P.format("v5aux3", "full1") + "_extra", "ID + flip": P.format("v5aux3noreg", "idflip") + "_extra",
          "ID only": P.format("v5aux3idonly", "full1") + "_extra"}
OUT = "plots_electron/v5aux3_full1/final_epoch39/tau_vs_prompt"
COL = ["#5790fc", "#e42536", "#f89c20", "#9c9ca1", "#964a8b"]
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
os.makedirs(OUT, exist_ok=True)


def read(d, extra=False):
    br = ["Lepton_pt", "Lepton_eta", "prompt", "tau", "score_prompt", "score_tau"] + (["Lepton_sip3d_sig", "Lepton_dxy"] if extra else [])
    a = [uproot.open(f)["Events"].arrays(br, library="np") for f in sorted(glob.glob(f"{d}/pred_*.root"))]
    a = {k: np.concatenate([x[k] for x in a]) for k in br}
    m = (a["Lepton_pt"] > 30) & (a["Lepton_pt"] < 250) & (np.abs(a["Lepton_eta"]) < 2.5) & (a["prompt"] | a["tau"])
    return {k: v[m] for k, v in a.items()}


curves = {}
for i, (name, d) in enumerate(MODELS.items()):
    a = read(d, extra=(i == 0))
    y = a["tau"].astype(int)
    curves[name] = (y, a["score_tau"] / np.maximum(a["score_tau"] + a["score_prompt"], 1e-12))
    if i == 0:
        nsig, nbkg = y.sum(), (1 - y).sum()
        refs = {"|SIP$_{3D}$| significance": (y, np.abs(a["Lepton_sip3d_sig"])), "|$d_{xy}$|": (y, np.abs(a["Lepton_dxy"]))}
curves.update(refs)

hep.style.use("CMS")
fig, (ax, rx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0))
grid = np.linspace(0.02, 1, 400)
ref = None
lines = []
for i, (name, (y, s)) in enumerate(curves.items()):
    fpr, tpr, _ = roc_curve(y, s)
    b = np.interp(grid, tpr, fpr)
    ax.plot(grid, b, color=COL[i], ls=LS[i], lw=2.2, label=f"{name} (AUC {roc_auc_score(y, s):.4f})")
    if ref is None:
        ref = b
    rx.plot(grid, b / np.maximum(ref, 1e-9), color=COL[i], ls=LS[i], lw=2.2)
    lines.append(f"{name}: AUC {roc_auc_score(y, s):.5f}, prompt eff. at tau eff. 0.5 / 0.8 = {np.interp(0.5, tpr, fpr):.4f} / {np.interp(0.8, tpr, fpr):.4f}")
ax.set_yscale("log")
ax.set_ylim(1.2e-3, 5)
ax.set_ylabel("Prompt electron efficiency")
ax.legend(loc="lower right", fontsize=15, frameon=False)
ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=20, fontstyle="italic")
ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=20)
ax.text(0.04, 0.95, f"t$\\bar{{t}}$ + DY, 30 < $p_T$ < 250 GeV, |$\\eta$| < 2.5\n{nsig} tau e, {nbkg} prompt e", transform=ax.transAxes,
        va="top", fontsize=16)
rx.axhline(1, color="black", lw=1)
rx.set_yscale("log")
rx.set_ylim(0.5, 20)
rx.set_yticks([1, 10])
rx.set_xlim(0, 1)
rx.set_ylabel("Ratio to full")
rx.set_xlabel("Tau electron efficiency")
fig.text(0.0, -0.01, "Test set: ParTSamples2024 electron Parquet, test slice event % 10 >= 9, frozen lists (batches *0), DY = DYto2E (3 samples), "
         "TT = TTto2L2Nu + TTtoLNu2Q + TTto4Q. No isolation or IP selection. Discriminant: score_tau / (score_tau + score_prompt), "
         "checkpoint epoch 39 of each 40-epoch run (4 GPUs x BS 2048).", ha="left", va="top", fontsize=11, wrap=True)
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/roc_tau_vs_prompt.{e}", bbox_inches="tight", dpi=300 if e == "png" else None)
open(f"{OUT}/roc_tau_vs_prompt.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
