"""Checks of the v5aux extra outputs on the held-out test slice (all samples, no preselection).

Runs in RUNS are overlaid. Charge flip (codes 1-3): predicted vs true flip rate vs pT and |eta|, ROC.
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
RUNS = {"v5aux": P, "v5aux mdmm": P.replace("_v5aux.", "_v5auxmdmm."),
        "v5aux TT v3": P.replace("trainingTest_v1.", "fromjules_v3."), "v5aux DSCB": P.replace("_v5aux.", "_v5auxdscb.")}
COL = {"v5aux": "#5790fc", "v5aux mdmm": "#7a21dd", "v5aux TT v3": "#e42536", "v5aux DSCB": "#228b22"}
LS = {"v5aux": "-", "v5aux mdmm": "--", "v5aux TT v3": "-.", "v5aux DSCB": ":"}
KEY = ["event_no", "Lepton_pt", "Lepton_eta"]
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
    y = d["flip_label"].values == 1
    S = {r: d[f"{r}:score_chargeflip"].values for r in RUNS}
    for r, s in S.items():
        bce = -np.mean(np.where(y, np.log(np.clip(s, 1e-7, 1)), np.log(np.clip(1 - s, 1e-7, 1))))
        print(f"flip {r}: {len(d)} electrons, {y.sum()} flips, AUC {roc_auc_score(y, s):.5f}, BCE {bce:.5f}, "
              f"mean predicted {s.mean():.5f} vs true {y.mean():.5f}")
    for var, edges, xl, stem, logx in (
            ("Lepton_pt", np.array([5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 250, 1000]), r"Electron $p_T$ [GeV]", "flip_vs_pt", True),
            ("abseta", np.array([0, 0.4, 0.8, 1.2, 1.444, 1.566, 1.8, 2.0, 2.2, 2.5]), r"Electron $|\eta|$", "flip_vs_eta", False)):
        x = np.abs(d["Lepton_eta"].values) if var == "abseta" else d[var].values
        _, masks = binned(x, edges)
        ctr = 0.5 * (edges[1:] + edges[:-1])
        n = np.array([m.sum() for m in masks])
        k = np.array([y[m].sum() for m in masks])
        pred = {r: np.array([s[m].mean() if m.any() else np.nan for m in masks]) for r, s in S.items()}
        true = k / np.maximum(n, 1)
        err = np.sqrt(np.maximum(k, 1)) / np.maximum(n, 1)  # Poisson on the flip count
        hep.style.use("CMS")
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0})
        ax.errorbar(ctr, true, yerr=err, xerr=0.5 * np.diff(edges), fmt="o", color="k", label="True flip rate (stat. unc.)")
        for r in RUNS:
            ax.stairs(pred[r], edges, color=COL[r], ls=LS[r], lw=2.5, label=f"Mean predicted flip probability, {r}")
        ax.set_yscale("log")
        allp = np.concatenate(list(pred.values()))
        ax.set_ylim(np.nanmin(np.r_[true[true > 0], allp]) / 3, np.nanmax(np.r_[true, allp]) * 30)
        ax.set_ylabel("Charge-flip rate", fontsize=20)
        ax.legend(loc="upper right", fontsize=15, frameon=False)
        label(ax, "Prompt + tau, test slice")
        tt = np.where(true > 0, true, np.nan)
        for j, r in enumerate(RUNS):
            rax.errorbar(ctr * (1 + 0.03 * (j - 0.5)) if logx else ctr + 0.02 * (j - 0.5), pred[r] / tt, yerr=err / tt * pred[r] / tt,
                         fmt="o" if j == 0 else "s", color=COL[r])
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
        print(pd.DataFrame(dict(lo=edges[:-1], hi=edges[1:], n=n, flips=k, true=true, **{f"pred {r}": v for r, v in pred.items()})).to_string(
            index=False, float_format=lambda v: f"{v:.5f}"))
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10, 9))
    for r, s in S.items():
        f, t, _ = roc_curve(y, s)
        ax.plot(t, f, color=COL[r], ls=LS[r], lw=2.5, label=f"{r} flip output (AUC {roc_auc_score(y, s):.4f})")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(1e-4, 30)
    ax.set_xlabel("Flipped-electron efficiency", fontsize=20)
    ax.set_ylabel("Correct-charge electron efficiency", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=15, frameon=False)
    label(ax, "Prompt + tau, test slice")
    save(fig, "flip_roc")
    # calibration: true flip rate in bins of the predicted probability
    pe = np.r_[0, np.logspace(-5, 0, 21)]
    fig, ax = plt.subplots(figsize=(10, 9))
    for r, s in S.items():
        i = np.clip(np.digitize(s, pe) - 1, 0, len(pe) - 2)
        n = np.bincount(i, minlength=len(pe) - 1); k = np.bincount(i, weights=y, minlength=len(pe) - 1)
        mp_ = np.bincount(i, weights=s, minlength=len(pe) - 1) / np.maximum(n, 1)
        ok = n >= 20
        ax.errorbar(mp_[ok], (k / np.maximum(n, 1))[ok], yerr=(np.sqrt(np.maximum(k, 1)) / np.maximum(n, 1))[ok], fmt="o" if r == "v5aux" else "s",
                    color=COL[r], label=r)
    ax.plot([1e-5, 1], [1e-5, 1], color="k", lw=1, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 1.5); ax.set_ylim(1e-5, 30)
    ax.set_xlabel("Mean predicted flip probability (bin)", fontsize=20)
    ax.set_ylabel("True flip rate", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=15, frameon=False)
    label(ax, "Prompt + tau, test slice")
    save(fig, "flip_calibration")


def reg_plots(df):
    d = df[df["reg_weight"] > 0]
    g, t = d["Lepton_genDressedPt"].values, d["reg_target"].values
    w = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731
    for xv, xlab, stem in ((g, r"Dressed gen $p_T$ [GeV]", "ptreg_vs_genpt"),
                           (d["Lepton_pt"].values, r"Reconstructed $p_T$ [GeV]", "ptreg_vs_recopt")):
        A = {}
        edges = np.array([5, 8, 11, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 250, 500])
        _, masks = binned(xv, edges)
        ctr = np.sqrt(edges[1:] * edges[:-1])
        for run in RUNS:
            q16, q50, q84 = (d[f"{run}:{c}"].values for c in ("reg_q16", "reg_q50", "reg_q84"))
            r = t - q50
            print(f"[{stem}] regression {run}: {len(d)} prompt electrons; log(gen/reco) median {np.median(t):+.5f} width {w(t):.5f} -> "
                  f"after q50 median {np.median(r):+.5f} width {w(r):.5f}; coverage below q16/q50/q84 "
                  f"{np.mean(t < q16):.3f}/{np.mean(t < q50):.3f}/{np.mean(t < q84):.3f}")
            rows = []
            for m in masks:
                if m.sum() < 30:
                    rows.append([np.nan] * 8)
                    continue
                rows.append([m.sum(), np.median(t[m]), w(t[m]), np.median(r[m]), w(r[m]), np.mean(t[m] < q16[m]),
                             np.mean(t[m] < q50[m]), np.mean(t[m] < q84[m])])
            A[run] = a = np.array(rows, dtype=float)
            print(pd.DataFrame(a, columns=["n", "med_before", "w_before", "med_after", "w_after", "cov16", "cov50", "cov84"],
                               index=[f"{lo:g}-{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]).to_string(float_format=lambda v: f"{v:.4f}"))
        a = A["v5aux"]
        hep.style.use("CMS")
        fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(10, 13), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1], "hspace": 0})
        ax.plot(ctr, a[:, 1], "o-", color=C1, label=r"Uncorrected $p_T$")
        for run in RUNS:
            ax.plot(ctr, A[run][:, 3], "s", ls=LS[run], color=COL[run], label=rf"Corrected ($p_T \times e^{{q_{{50}}}}$), {run}")
        ax.axhline(0, color="k", lw=1)
        ax.set_ylabel("Median of\n" + r"log($p_T^{gen}$ / $p_T$)", fontsize=17)
        ax.set_ylim(-0.03, 0.05)
        ax.legend(loc="upper right", fontsize=15, frameon=False)
        label(ax, "Prompt, dressed gen lepton, test slice")
        bx.plot(ctr, a[:, 2], "o-", color=C1)
        for run in RUNS:
            bx.plot(ctr, A[run][:, 4], "s", ls=LS[run], color=COL[run])
        bx.set_ylabel("68% half width", fontsize=17)
        bx.set_ylim(0, 0.08 if stem == "ptreg_vs_genpt" else 0.14)
        for run in RUNS:
            b_ = A[run]; lab = run == "v5aux"
            cx.plot(ctr, b_[:, 5], "v", ls=LS[run], color=C2, label=r"Fraction below $q_{16}$" if lab else None)
            cx.plot(ctr, b_[:, 6], "s", ls=LS[run], color=C0, label=r"Fraction below $q_{50}$" if lab else None)
            cx.plot(ctr, b_[:, 7], "^", ls=LS[run], color=C1, label=r"Fraction below $q_{84}$" if lab else None)
        cx.text(0.98, 0.04, ", ".join(f"{LS[r]} {r}" for r in RUNS), transform=cx.transAxes, ha="right", fontsize=13)
        for v in (0.16, 0.5, 0.84):
            cx.axhline(v, color="k", lw=1, ls=":")
        cx.set_ylim(0, 1.15)
        cx.set_ylabel("Coverage", fontsize=17)
        cx.legend(loc="upper left", ncol=3, fontsize=13, frameon=False)
        cx.set_xscale("log")
        cx.set_xticks([5, 10, 20, 50, 100, 200, 500])
        cx.set_xticklabels(["5", "10", "20", "50", "100", "200", "500"])
        cx.set_xlim(edges[0], edges[-1])
        cx.set_xlabel(xlab, fontsize=20)
        save(fig, stem)

    # resolution vs |eta|, all prompt electrons with a dressed gen lepton
    ee = np.array([0, 0.4, 0.8, 1.2, 1.444, 1.566, 1.8, 2.0, 2.2, 2.5])
    ae = np.abs(d["Lepton_eta"].values)
    _, em = binned(ae, ee)
    ec = 0.5 * (ee[1:] + ee[:-1])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"hspace": 0})
    ax.plot(ec, [np.median(t[m]) for m in em], "o-", color=C1, label=r"Uncorrected $p_T$")
    bx.plot(ec, [w(t[m]) for m in em], "o-", color=C1)
    for run in RUNS:
        r = t - d[f"{run}:reg_q50"].values
        ax.plot(ec, [np.median(r[m]) for m in em], "s", ls=LS[run], color=COL[run], label=f"Corrected, {run}")
        bx.plot(ec, [w(r[m]) for m in em], "s", ls=LS[run], color=COL[run])
    for x_ in (ax, bx):
        x_.axvspan(1.444, 1.566, color="0.9")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Median of\n" + r"log($p_T^{gen}$ / $p_T$)", fontsize=17)
    ax.set_ylim(-0.03, 0.06)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=15, frameon=False)
    label(ax, "Prompt, dressed gen lepton, test slice")
    bx.set_ylabel("68% half width", fontsize=17)
    bx.set_ylim(0, 0.1)
    bx.set_xlabel(r"Electron $|\eta|$", fontsize=20)
    bx.set_xlim(0, 2.5)
    save(fig, "ptreg_vs_eta")
    # target and predicted q50 distributions in reco pT slices, and q50 vs target
    rp = d["Lepton_pt"].values
    hb = np.linspace(-0.3, 0.5, 161)
    fig, axs = plt.subplots(2, 2, figsize=(16, 13))
    for ax, (lo, hi) in zip(axs.flat, ((5, 15), (15, 30), (30, 60), (60, 1000))):
        m = (rp >= lo) & (rp < hi)
        ax.hist(t[m], hb, histtype="step", lw=2.5, color="k", label="Target log($p_T^{gen}$ / $p_T$)")
        for run in RUNS:
            ax.hist(d[f"{run}:reg_q50"].values[m], hb, histtype="step", lw=2.5, ls=LS[run], color=COL[run], label=f"Predicted $q_{{50}}$, {run}")
        ax.set_yscale("log")
        ax.set_ylim(0.5, ax.get_ylim()[1] * 20)
        ax.set_xlabel(r"log($p_T^{gen}$ / $p_T$)", fontsize=18)
        ax.set_ylabel("Electrons / 0.005", fontsize=18)
        ax.text(0.04, 0.95, f"Prompt, test slice\n{lo} $\\leq$ reco $p_T$ < {hi} GeV", transform=ax.transAxes, va="top", fontsize=15)
        if lo == 5:
            ax.legend(loc="upper right", fontsize=13, frameon=False)
    axs[0, 0].text(0.0, 1.01, "Private work (CMS simulation)", transform=axs[0, 0].transAxes, va="bottom", fontsize=18, fontstyle="italic")
    axs[0, 1].text(1.0, 1.01, "2024 (13.6 TeV)", transform=axs[0, 1].transAxes, ha="right", va="bottom", fontsize=18)
    fig.tight_layout()
    save(fig, "ptreg_target_vs_pred")
    from matplotlib.colors import LogNorm
    fig, axs = plt.subplots(1, len(RUNS), figsize=(10 * len(RUNS), 9))
    for ax, run in zip(axs, RUNS):
        h = ax.hist2d(t, d[f"{run}:reg_q50"].values, bins=[np.linspace(-0.3, 0.5, 161), np.linspace(-0.1, 0.3, 161)], norm=LogNorm(), cmap="viridis")
        fig.colorbar(h[3], ax=ax, label="Electrons")
        ax.plot([-0.1, 0.3], [-0.1, 0.3], color="r", lw=1, ls=":")
        ax.set_xlabel(r"Target log($p_T^{gen}$ / $p_T$)", fontsize=18)
        ax.set_ylabel(r"Predicted $q_{50}$", fontsize=18)
        ax.text(0.04, 0.95, f"Prompt, test slice, {run}", transform=ax.transAxes, va="top", fontsize=15)
    axs[0].text(0.0, 1.01, "Private work (CMS simulation)", transform=axs[0].transAxes, va="bottom", fontsize=18, fontstyle="italic")
    axs[-1].text(1.0, 1.01, "2024 (13.6 TeV)", transform=axs[-1].transAxes, ha="right", va="bottom", fontsize=18)
    save(fig, "ptreg_pred_vs_target_2d")
    bins = np.linspace(-0.4, 0.3, 141)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.hist(t, bins, histtype="step", lw=2.5, color=C1, label=f"Uncorrected (68% half width {w(t):.4f})")
    for run in RUNS:
        r = t - d[f"{run}:reg_q50"].values
        ax.hist(r, bins, histtype="step", lw=2.5, ls=LS[run], color=COL[run], label=f"Corrected, {run} (68% half width {w(r):.4f})")
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 50)
    ax.set_xlabel(r"log($p_T^{gen}$ / $p_T$)", fontsize=20)
    ax.set_ylabel("Electrons / 0.005", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=15, frameon=False)
    label(ax, "Prompt, dressed gen lepton, test slice")
    save(fig, "ptreg_residual")


def main():
    OWN = ["score_chargeflip", "reg_q16", "reg_q50", "reg_q84"]
    parts = []
    for s in ("dy", "qcd", "tt"):
        base = None
        for run, p in RUNS.items():
            a = uproot.open(f"{p}/pred_{s}.root")["Events"].arrays(BR + ["event_no"], library="pd")
            a = a.rename(columns={c: f"{run}:{c}" for c in OWN})
            if base is None:
                base = a
            else:  # runs with other loader settings write the test events in another order: join by key
                n = len(base)
                base = base.merge(a[KEY + [f"{run}:{c}" for c in OWN]], on=KEY, how="inner", validate="1:1")
                assert len(base) == n == len(a), (run, s, n, len(base), len(a))
        parts.append(base)
    df = pd.concat(parts, ignore_index=True)
    flip_plots(df)
    reg_plots(df)


if __name__ == "__main__":
    main()
