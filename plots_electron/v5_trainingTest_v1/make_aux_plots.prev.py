"""Checks of the v5aux extra outputs on the held-out test slice (all samples, no preselection).

Charge flip (codes 1-3): predicted vs true flip rate vs pT and |eta|, ROC.
pT regression (prompt with a dressed gen lepton): median and 68% half width of log(gen pT / pT) before and after
the correction (q50), and the q16 / q84 coverage, vs dressed gen pT. Run from the repo root.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
import uproot
from sklearn.metrics import roc_auc_score, roc_curve

OUT = os.path.dirname(os.path.abspath(__file__))
P = "predict/electron_ParT_v5aux.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1"
BR = ["Lepton_pt", "Lepton_eta", "Lepton_genDressedPt", "flip_label", "reg_target", "reg_weight",
      "score_chargeflip", "reg_q16", "reg_q50", "reg_q84"]
C0, C1, C2 = "#5790fc", "#e42536", "#f89c20"


def label(ax, text):
    ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=20, fontstyle="italic")
    ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=20)
    ax.text(0.04, 0.95, text, transform=ax.transAxes, va="top", fontsize=16)


def save(fig, stem):
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)
    plt.close(fig)


def binned(x, edges, *cols):
    i = np.digitize(x, edges) - 1
    return i, [(i == b) for b in range(len(edges) - 1)]


def flip_plots(df):
    d = df[df["flip_label"] >= 0]
    y, s = d["flip_label"].values == 1, d["score_chargeflip"].values
    print(f"flip: {len(d)} electrons, {y.sum()} flips, AUC {roc_auc_score(y, s):.5f}, "
          f"mean predicted {s.mean():.5f} vs true {y.mean():.5f}")
    for var, edges, xl, stem, logx in (
            ("Lepton_pt", np.array([5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 250, 1000]), r"Electron $p_T$ [GeV]", "flip_vs_pt", True),
            ("abseta", np.array([0, 0.4, 0.8, 1.2, 1.444, 1.566, 1.8, 2.0, 2.2, 2.5]), r"Electron $|\eta|$", "flip_vs_eta", False)):
        x = np.abs(d["Lepton_eta"].values) if var == "abseta" else d[var].values
        _, masks = binned(x, edges)
        ctr = 0.5 * (edges[1:] + edges[:-1])
        n = np.array([m.sum() for m in masks])
        k = np.array([y[m].sum() for m in masks])
        pred = np.array([s[m].mean() if m.any() else np.nan for m in masks])
        true = k / np.maximum(n, 1)
        err = np.sqrt(np.maximum(k, 1)) / np.maximum(n, 1)  # Poisson on the flip count
        hep.style.use("CMS")
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0})
        ax.errorbar(ctr, true, yerr=err, xerr=0.5 * np.diff(edges), fmt="o", color="k", label="True flip rate (stat. unc.)")
        ax.stairs(pred, edges, color=C0, lw=2.5, label="Mean predicted flip probability")
        ax.set_yscale("log")
        ax.set_ylim(np.nanmin(np.r_[true[true > 0], pred]) / 3, np.nanmax(np.r_[true, pred]) * 30)
        ax.set_ylabel("Charge-flip rate", fontsize=20)
        ax.legend(loc="upper right", fontsize=15, frameon=False)
        label(ax, "Prompt + tau, test slice")
        rax.errorbar(ctr, pred / np.where(true > 0, true, np.nan), yerr=err / np.where(true > 0, true, np.nan) * pred / np.where(true > 0, true, np.nan),
                     fmt="o", color=C0)
        rax.axhline(1, color="k", lw=1)
        rax.set_ylim(0.5, 1.5)
        rax.set_yticks([0.75, 1, 1.25])
        rax.set_ylabel("Pred. / true", fontsize=16)
        rax.set_xlabel(xl, fontsize=20)
        if logx:
            rax.set_xscale("log")
            rax.set_xticks([5, 10, 20, 50, 100, 200, 500, 1000])
            rax.set_xticklabels(["5", "10", "20", "50", "100", "200", "500", "1000"])
        rax.set_xlim(edges[0], edges[-1])
        save(fig, stem)
        print(pd.DataFrame(dict(lo=edges[:-1], hi=edges[1:], n=n, flips=k, true=true, pred=pred)).to_string(
            index=False, float_format=lambda v: f"{v:.5f}"))
    f, t, _ = roc_curve(y, s)
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.plot(t, f, color=C0, lw=2.5, label=f"v5aux flip output (AUC {roc_auc_score(y, s):.4f})")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(1e-4, 30)
    ax.set_xlabel("Flipped-electron efficiency", fontsize=20)
    ax.set_ylabel("Correct-charge electron efficiency", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=15, frameon=False)
    label(ax, "Prompt + tau, test slice")
    save(fig, "flip_roc")


def reg_plots(df):
    d = df[df["reg_weight"] > 0]
    g, t, q16, q50, q84 = (d[c].values for c in ("Lepton_genDressedPt", "reg_target", "reg_q16", "reg_q50", "reg_q84"))
    r = t - q50
    w = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731
    print(f"regression: {len(d)} prompt electrons; log(gen/reco) median {np.median(t):+.5f} width {w(t):.5f} -> "
          f"after q50 median {np.median(r):+.5f} width {w(r):.5f}; coverage below q16/q50/q84 "
          f"{np.mean(t < q16):.3f}/{np.mean(t < q50):.3f}/{np.mean(t < q84):.3f}")
    edges = np.array([5, 8, 11, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 250, 500])
    _, masks = binned(g, edges)
    ctr = np.sqrt(edges[1:] * edges[:-1])
    rows = []
    for m in masks:
        if m.sum() < 30:
            rows.append([np.nan] * 8)
            continue
        rows.append([m.sum(), np.median(t[m]), w(t[m]), np.median(r[m]), w(r[m]), np.mean(t[m] < q16[m]),
                     np.mean(t[m] < q50[m]), np.mean(t[m] < q84[m])])
    a = np.array(rows, dtype=float)
    print(pd.DataFrame(a, columns=["n", "med_before", "w_before", "med_after", "w_after", "cov16", "cov50", "cov84"],
                       index=[f"{lo:g}-{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]).to_string(float_format=lambda v: f"{v:.4f}"))
    hep.style.use("CMS")
    fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(10, 13), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1], "hspace": 0})
    ax.plot(ctr, a[:, 1], "o-", color=C1, label=r"Uncorrected $p_T$")
    ax.plot(ctr, a[:, 3], "s-", color=C0, label=r"Corrected, $p_T \times e^{q_{50}}$")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Median of\n" + r"log($p_T^{gen}$ / $p_T$)", fontsize=17)
    ax.set_ylim(-0.03, 0.05)
    ax.legend(loc="upper right", fontsize=15, frameon=False)
    label(ax, "Prompt, dressed gen lepton, test slice")
    bx.plot(ctr, a[:, 2], "o-", color=C1)
    bx.plot(ctr, a[:, 4], "s-", color=C0)
    bx.set_ylabel("68% half width", fontsize=17)
    bx.set_ylim(0, 0.08)
    cx.plot(ctr, a[:, 5], "v-", color=C2, label=r"Fraction below $q_{16}$")
    cx.plot(ctr, a[:, 6], "s-", color=C0, label=r"Fraction below $q_{50}$")
    cx.plot(ctr, a[:, 7], "^-", color=C1, label=r"Fraction below $q_{84}$")
    for v in (0.16, 0.5, 0.84):
        cx.axhline(v, color="k", lw=1, ls=":")
    cx.set_ylim(0, 1.15)
    cx.set_ylabel("Coverage", fontsize=17)
    cx.legend(loc="upper left", ncol=3, fontsize=13, frameon=False)
    cx.set_xscale("log")
    cx.set_xticks([5, 10, 20, 50, 100, 200, 500])
    cx.set_xticklabels(["5", "10", "20", "50", "100", "200", "500"])
    cx.set_xlim(edges[0], edges[-1])
    cx.set_xlabel(r"Dressed gen $p_T$ [GeV]", fontsize=20)
    save(fig, "ptreg_vs_genpt")
    bins = np.linspace(-0.4, 0.3, 141)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.hist(t, bins, histtype="step", lw=2.5, color=C1, label=f"Uncorrected (68% half width {w(t):.4f})")
    ax.hist(r, bins, histtype="step", lw=2.5, color=C0, label=f"Corrected (68% half width {w(r):.4f})")
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 50)
    ax.set_xlabel(r"log($p_T^{gen}$ / $p_T$)", fontsize=20)
    ax.set_ylabel("Electrons / 0.005", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=15, frameon=False)
    label(ax, "Prompt, dressed gen lepton, test slice")
    save(fig, "ptreg_residual")


def main():
    df = pd.concat([uproot.open(f"{P}/pred_{s}.root")["Events"].arrays(BR, library="pd") for s in ("dy", "qcd", "tt")],
                   ignore_index=True)
    flip_plots(df)
    reg_plots(df)


if __name__ == "__main__":
    main()
