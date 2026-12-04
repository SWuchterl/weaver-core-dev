"""Detail plots for the muon / electron (LEPTON=electron) v5aux3 test: full-range ROCs (pT bins, per class pair), score shapes, and regression closure
(response, closure vs reco pT and |eta|, pulls, uncertainty calibration, Z mass; electrons: charge flip). Run from the repo root:
    python plots_muon/v5aux3_parts2024/make_detail_plots.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_plots import BKG_LABEL, CLASSES, COLORS, EL, LN, STYLE, TARGETS, TCOL, OUT, load, ratio_panel, ref_scores, save  # noqa: E402

MMU = 0.000511 if EL else 0.1056584
LL = "ee" if EL else r"\mu\mu"
CCOL = {"prompt": "#5790fc", "tau": "#f89c20", "b": "#e42536", "c": "#964a8b", "conversion": "#228b22", "fake": "#9c9ca1"}
W68 = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731


def header(ax, text, fs=18):
    ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=fs, fontstyle="italic")
    ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=fs)
    if text:
        ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top", fontsize=fs - 3)


def logpt_axis(ax, lo=5, hi=1000):
    ax.set_xscale("log")
    t = [x for x in (5, 10, 20, 50, 100, 200, 500, 1000) if lo <= x <= hi]
    ax.set_xticks(t)
    ax.set_xticklabels([str(x) for x in t])
    ax.set_xlim(lo, hi)


def roc_panel(ax, y, s, text, xlab, ylab):
    grid, curves = np.linspace(0.3, 1, 300), {}
    for name, sc in s.items():
        f, t, _ = roc_curve(y, sc)
        curves[name] = np.interp(grid, t, f)
        ax.plot(t, f, color=COLORS.get(name, "k"), ls=STYLE.get(name, "-"), lw=2.2, label=f"{name} (AUC {sk_auc(f, t):.4f})")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-4, 1.5)
    ax.grid(True, which="major", alpha=0.3)
    ax.set_xlabel(xlab, fontsize=17)
    ax.set_ylabel(ylab, fontsize=17)
    ax.legend(loc="best", fontsize=12, frameon=False)
    header(ax, text + f"\n{int(y.sum())} sig., {int((~y).sum())} bkg.", fs=15)
    ref = next(iter(s))
    if len(s) > 1 and not all(np.isnan(v).all() for k, v in s.items() if k != ref):
        ratio_panel(ax, grid, curves, ref, lambda n: COLORS.get(n, "k"), lambda n: STYLE.get(n, "-"), f"Ratio to\n{ref}", xlab,
                    floor=1.0 / max((~y).sum(), 1))


def rocs(df, pre):
    sig = (df["prompt"] | df["tau"]).values
    tt = (df["sample"] == "tt").values
    pt = df["Lepton_pt"].values
    s = {"v5aux3": (df["score_prompt"] + df["score_tau"]).values, **ref_scores(df)}
    hep.style.use("CMS")
    for stem, base, lab in (("roc_full_promptTau_vs_rest_ptbins_TT", pre & tt, r"$t\bar{t}$, presel."),
                            ("roc_full_promptTau_vs_rest_ptbins_all", pre, r"$t\bar{t}$ + DY, presel.")):
        fig, axs = plt.subplots(2, 2, figsize=(16, 15))
        for ax, (lo, hi) in zip(axs.flat, ((10, 20), (20, 50), (50, 100), (100, 1000))):
            m = base & (pt >= lo) & (pt < hi)
            roc_panel(ax, sig[m], {k: v[m] for k, v in s.items()}, f"{lab}, {lo} $\\leq p_T$ < {hi} GeV",
                      "Signal efficiency (prompt + tau)", "Background efficiency")
        fig.tight_layout()
        save(fig, stem)
    # class pairs: v5aux3 ratios of its own scores vs PNet (prompt, tau, heavy = b + c, light = fake)
    P = {c: df[f"score_{c}"].values for c in CLASSES}
    Q = {c: (np.full(len(df), np.nan) if EL else df[f"Lepton_ID_PNet_{c}"].values) for c in ("prompt", "tau", "heavy", "light")}
    r = lambda a, b: a / np.maximum(a + b, 1e-12)  # noqa: E731
    pairs = (("prompt vs fake", df["prompt"].values, df["fake"].values, r(P["prompt"], P["fake"]), r(Q["prompt"], Q["light"]), pre & tt),
             ("prompt vs b + c", df["prompt"].values, (df["b"] | df["c"]).values, r(P["prompt"], P["b"] + P["c"]),
              r(Q["prompt"], Q["heavy"]), pre & tt),
             ("b + c vs fake", (df["b"] | df["c"]).values, df["fake"].values, r(P["b"] + P["c"], P["fake"]), r(Q["heavy"], Q["light"]),
              tt),
             ("tau vs prompt", df["tau"].values, df["prompt"].values, r(P["tau"], P["prompt"]), r(Q["tau"], Q["prompt"]), tt))
    if EL:
        pairs += (("conversion vs fake", df["conversion"].values, df["fake"].values, r(P["conversion"], P["fake"]), Q["light"], tt),
                  ("prompt vs conversion", df["prompt"].values, df["conversion"].values, r(P["prompt"], P["conversion"]), Q["light"],
                   pre & tt))
    nc = (len(pairs) + 1) // 2
    fig, axs = plt.subplots(2, nc, figsize=(8 * nc, 15))
    for ax, (name, a, b, sv, sp, sel) in zip(axs.flat, pairs):
        m = sel & (a | b)
        sl = "no presel." if np.array_equal(sel, tt) else "presel."
        roc_panel(ax, a[m], {"v5aux3": sv[m]} if EL else {"v5aux3": sv[m], "PNet (deployed)": sp[m]}, rf"$t\bar{{t}}$, {sl}: {name}",
                  f"Efficiency ({name.split(' vs ')[0]})", f"Efficiency ({name.split(' vs ')[1]})")
    fig.tight_layout()
    save(fig, "roc_full_class_pairs_TT")
    # score shapes per true class (no selection, all samples)
    fig, axs = plt.subplots(2, 4 if EL else 3, figsize=(28 if EL else 21, 13))
    bins = np.linspace(0, 1, 51)
    for ax, c in zip(axs.flat, CLASSES + ["prompt+tau"]):
        v = (df["score_prompt"] + df["score_tau"]).values if c == "prompt+tau" else df[f"score_{c}"].values
        for t in CLASSES:
            m = df[t].values
            ax.hist(v[m], bins=bins, histtype="step", lw=2, color=CCOL[t], density=True, label=f"true {t}")
        ax.set_yscale("log")
        ax.set_xlabel(f"v5aux3 score: {c}", fontsize=17)
        ax.set_ylabel("Normalised", fontsize=17)
        ax.legend(loc="upper center", fontsize=12, frameon=False, ncol=2)
        header(ax, "", fs=14)
    if EL:
        axs.flat[-1].axis("off")
    fig.tight_layout()
    save(fig, "scores_per_true_class")


def regression(df):
    hep.style.use("CMS")
    pbins = ((5, 15), (15, 30), (30, 50), (50, 100), (100, 250), (250, 1000))
    for tg, (gen, glab) in TARGETS.items():
        d = df[df[f"reg_weight_{tg}"] > 0]
        t, q50 = d[f"reg_target_{tg}"].values, d[f"reg_{tg}_q50"].values
        g = d[gen].values
        fig, axs = plt.subplots(2, 3, figsize=(21, 13))
        for ax, (lo, hi) in zip(axs.flat, pbins):
            m = (g >= lo) & (g < hi)
            before, after = np.exp(-t[m]), np.exp(q50[m] - t[m])  # reco / gen, corrected / gen
            span = max(4 * W68(before), 0.03)
            bins = np.linspace(1 - 2.5 * span, 1 + 2.5 * span, 81)
            ax.hist(np.clip(before, bins[0], bins[-1]), bins=bins, histtype="step", lw=2, color="k",
                    label=f"reco / gen: med. {np.median(before):.4f}, w68 {W68(before):.4f}")
            ax.hist(np.clip(after, bins[0], bins[-1]), bins=bins, histtype="step", lw=2.5, color=TCOL[tg],
                    label=f"corr. / gen: med. {np.median(after):.4f}, w68 {W68(after):.4f}")
            ax.set_yscale("log")
            ax.set_ylim(0.5, ax.get_ylim()[1] * 30)
            ax.set_xlabel(f"$p_T$ / gen $p_T$ ({glab}), overflow in last bins", fontsize=15)
            ax.set_ylabel(LN.capitalize(), fontsize=17)
            ax.legend(loc="upper left", fontsize=12, frameon=False)
            header(ax, f"\n\n{lo} $\\leq$ gen $p_T$ < {hi} GeV, {m.sum()} {LN}", fs=14)
        fig.tight_layout()
        save(fig, f"ptreg_response_{tg}")
    # closure in reconstructed quantities (what the correction sees): median and width of corr/gen - 1
    fig, axs = plt.subplots(2, 2, figsize=(17, 13), sharex="col")
    pe = np.array([5, 8, 11, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 250, 500, 1000])
    ee = np.array([0, 0.4, 0.8, 1.2, 1.444, 1.566, 2.0, 2.2, 2.5] if EL else [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4])
    for j, (var, edges) in enumerate((("Lepton_pt", pe), ("abseta", ee))):
        for tg in TARGETS:
            d = df[df[f"reg_weight_{tg}"] > 0]
            x = np.abs(d["Lepton_eta"].values) if var == "abseta" else d[var].values
            t, q50 = d[f"reg_target_{tg}"].values, d[f"reg_{tg}_q50"].values
            i = np.digitize(x, edges) - 1
            res = np.full((len(edges) - 1, 4), np.nan)
            for b in range(len(edges) - 1):
                m = i == b
                if m.sum() >= 50:
                    bf, af = np.exp(-t[m]), np.exp(q50[m] - t[m])
                    res[b] = [np.median(bf) - 1, np.median(af) - 1, W68(bf), W68(af)]
            for k, ax in enumerate(axs[:, j]):
                ax.stairs(100 * res[:, k * 2], edges, color=TCOL[tg], lw=1.5, ls=":")
                ax.stairs(100 * res[:, k * 2 + 1], edges, color=TCOL[tg], lw=2.5, label=f"{TARGETS[tg][1]} (dotted: before)")
        axs[0, j].axhline(0, color="k", lw=1)
        axs[0, j].set_ylabel("Median($p_T$ / gen $p_T$) - 1 [%]", fontsize=17)
        axs[1, j].set_ylabel("68% half width [%]", fontsize=17)
        axs[1, j].set_ylim(0, None)
        header(axs[0, j], f"Prompt {LN}", fs=15)
        if var == "Lepton_pt":
            logpt_axis(axs[1, j])
            axs[1, j].set_xlabel("Reconstructed $p_T$ [GeV]", fontsize=18)
        else:
            axs[1, j].set_xlim(0, ee[-1])
            axs[1, j].set_xlabel(r"Reconstructed $|\eta|$", fontsize=18)
    axs[0, 0].legend(loc="lower left", fontsize=12, frameon=False)
    fig.tight_layout()
    save(fig, "ptreg_closure_vs_reco")
    # pulls with asymmetric quantile widths, and predicted vs observed resolution
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 8.5))
    zb = np.linspace(-6, 6, 121)
    xg = np.linspace(-6, 6, 400)
    for tg in TARGETS:
        d = df[df[f"reg_weight_{tg}"] > 0]
        t = d[f"reg_target_{tg}"].values
        q16, q50, q84 = (d[f"reg_{tg}_{q}"].values for q in ("q16", "q50", "q84"))
        z = np.where(t > q50, (t - q50) / np.maximum(q84 - q50, 1e-6), (t - q50) / np.maximum(q50 - q16, 1e-6))
        ax.hist(np.clip(z, -5.99, 5.99), bins=zb, histtype="step", lw=2.2, color=TCOL[tg], density=True,
                label=f"{TARGETS[tg][1]}: |z|<1: {np.mean(np.abs(z) < 1):.3f}, |z|<2: {np.mean(np.abs(z) < 2):.3f}")
        sig = 0.5 * (q84 - q16)
        qs = np.quantile(sig, np.linspace(0, 1, 21))
        i = np.clip(np.digitize(sig, qs) - 1, 0, 19)
        ps = [sig[i == b].mean() for b in range(20)]
        ob = [W68(t[i == b] - q50[i == b]) for b in range(20)]
        ax2.plot(ps, ob, "o-", color=TCOL[tg], ms=6, label=TARGETS[tg][1])
    ax.plot(xg, np.exp(-xg ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="N(0, 1): 0.683, 0.954")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 3)
    ax.set_xlabel("Pull z = (target - q50) / (q84 - q50 or q50 - q16)", fontsize=16)
    ax.set_ylabel("Normalised", fontsize=17)
    ax.legend(loc="upper left", fontsize=12, frameon=False)
    header(ax, "", fs=15)
    lim = [0, max(ax2.get_xlim()[1], ax2.get_ylim()[1])]
    ax2.plot(lim, lim, "k:", lw=1)
    ax2.set_xlim(*lim)
    ax2.set_ylim(*lim)
    ax2.set_xlabel("Predicted (q84 - q16) / 2, mean in bin", fontsize=16)
    ax2.set_ylabel("Observed 68% half width of target - q50", fontsize=16)
    ax2.legend(loc="upper left", fontsize=13, frameon=False)
    header(ax2, f"\n\n\n\nPrompt {LN}, 20 bins of predicted width", fs=15)
    fig.tight_layout()
    save(fig, "ptreg_pulls_and_uncertainty_calibration")


def zmass(df):
    d = df[(df["sample"] == "dy") & df["prompt"] & (df["reg_weight_dressed"] > 0) & (df["reg_weight_prefsr"] > 0)]
    d = d[d.groupby(["file", "event_no"])["Lepton_pt"].transform("size") == 2].sort_values(["file", "event_no"])
    a, b = d.iloc[0::2], d.iloc[1::2]
    assert (a["event_no"].values == b["event_no"].values).all() and (a["file"].values == b["file"].values).all()
    os_ = (a["Lepton_charge"].values * b["Lepton_charge"].values) < 0

    def mass(pa, pb):
        ea, eb = (x.loc[:, ["Lepton_eta", "Lepton_phi"]].values for x in (a, b))
        p4 = lambda pt, eta, phi: np.stack([np.sqrt((pt * np.cosh(eta)) ** 2 + MMU ** 2), pt * np.cos(phi), pt * np.sin(phi),  # noqa: E731
                                            pt * np.sinh(eta)])
        s = p4(pa, ea[:, 0], ea[:, 1]) + p4(pb, eb[:, 0], eb[:, 1])
        return np.sqrt(np.maximum(s[0] ** 2 - s[1] ** 2 - s[2] ** 2 - s[3] ** 2, 0))[os_]

    ra, rb = a["Lepton_pt"].values, b["Lepton_pt"].values
    M = {"reco": mass(ra, rb)}
    for tg in ("dressed", "bare", "prefsr"):
        M[f"corr {tg}"] = mass(ra * np.exp(a[f"reg_{tg}_q50"].values), rb * np.exp(b[f"reg_{tg}_q50"].values))
        M[f"gen {tg}"] = mass(ra * np.exp(a[f"reg_target_{tg}"].values), rb * np.exp(b[f"reg_target_{tg}"].values))
    print(f"Z mass: {os_.sum()} opposite-charge prompt-{LN[:-1]} pairs in DY ({(~os_).sum()} same-charge pairs dropped)")
    hep.style.use("CMS")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 8.5))
    bins = np.linspace(70, 110, 161)
    st = {"reco": ("k", "-", 2), "corr dressed": (TCOL["dressed"], "-", 2.5), "corr bare": (TCOL["bare"], "-", 2.5),
          "corr prefsr": (TCOL["prefsr"], "-", 2.5), "gen dressed": (TCOL["dressed"], ":", 2), "gen bare": (TCOL["bare"], ":", 2),
          "gen prefsr": (TCOL["prefsr"], ":", 2)}
    for k, (c, ls, lw) in st.items():
        m = M[k]
        w = m[(m > 70) & (m < 110)]
        ax.hist(w, bins=bins, histtype="step", color=c, ls=ls, lw=lw,
                label=f"{k}: med. {np.median(w):.2f}, w68 {W68(w):.2f} GeV")
    ax.set_xlabel(rf"$m_{{{LL}}}$ [GeV] (reco angles)", fontsize=17)
    ax.set_ylabel("Pairs / 0.25 GeV", fontsize=17)
    ax.legend(loc="upper left", fontsize=12, frameon=False)
    header(ax, "", fs=15)
    rb_ = np.linspace(0.94, 1.06, 121)
    for tg in ("dressed", "bare", "prefsr"):
        for k, ls, lw in (("reco", ":", 1.8), (f"corr {tg}", "-", 2.5)):
            g = M[f"gen {tg}"]
            z = (g > 70) & (g < 110)  # Z window on the gen mass (no bias of the ratio); also removes m = 0 pairs
            r = M[k][z] / g[z]
            ax2.hist(np.clip(r, rb_[0], rb_[-1]), bins=rb_, histtype="step", color=TCOL[tg], ls=ls, lw=lw,
                     label=f"{k} / gen {tg}: med. {np.median(r):.4f}, w68 {W68(r):.4f}")
    ax2.set_xlabel(rf"$m_{{{LL}}}$ / $m_{{{LL}}}$(gen $p_T$, reco angles), 70 < $m_{{{LL}}}$(gen) < 110 GeV", fontsize=17)
    ax2.set_ylabel("Pairs", fontsize=17)
    ax2.set_yscale("log")
    ax2.set_ylim(10, ax2.get_ylim()[1] * 20)
    ax2.legend(loc="upper left", fontsize=11, frameon=False)
    header(ax2, "", fs=15)
    fig.tight_layout()
    save(fig, "zee_mass_closure" if EL else "zmumu_mass_closure")
    for k, m in M.items():
        w = m[(m > 70) & (m < 110)]
        print(f"  {k:14s} median {np.median(w):.3f}  w68 {W68(w):.3f}  (70-110 GeV, {len(w)} pairs)")


FLAGS = {"tightCharge $\\geq$ 1 (GsfScPix consistent)": "Lepton_isGsfScPixChargeConsistent",
         "tightCharge = 2 (GsfCtfScPix consistent)": "Lepton_isGsfCtfScPixChargeConsistent",
         "GsfCtf consistent": "Lepton_isGsfCtfChargeConsistent"}


def flip(df):
    d = df[df["flip_label"] >= 0]
    y, s = d["flip_label"].values == 1, d["score_chargeflip"].values
    bce = -np.mean(np.where(y, np.log(np.clip(s, 1e-7, 1)), np.log(np.clip(1 - s, 1e-7, 1))))
    print(f"flip: {len(d)} electrons, {y.sum()} flips, AUC {roc_auc_score(y, s):.5f}, BCE {bce:.5f}, mean pred {s.mean():.5f} vs true {y.mean():.5f}")
    hep.style.use("CMS")
    fig, axs = plt.subplots(2, 2, figsize=(17, 15))
    for ax, (x, edges, xl) in zip(axs[0], ((d["Lepton_pt"].values, np.array([5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 250, 1000]),
                                            r"Electron $p_T$ [GeV]"),
                                           (np.abs(d["Lepton_eta"].values), np.array([0, 0.4, 0.8, 1.2, 1.444, 1.566, 1.8, 2.0, 2.2, 2.5]),
                                            r"Electron $|\eta|$"))):
        i = np.digitize(x, edges) - 1
        n = np.array([(i == b).sum() for b in range(len(edges) - 1)])
        k = np.array([y[i == b].sum() for b in range(len(edges) - 1)])
        pr = np.array([s[i == b].mean() for b in range(len(edges) - 1)])
        ctr = 0.5 * (edges[1:] + edges[:-1])
        ax.errorbar(ctr, k / n, yerr=np.sqrt(np.maximum(k, 1)) / n, xerr=0.5 * np.diff(edges), fmt="o", color="k", label="True flip rate")
        ax.stairs(pr, edges, color="#5790fc", lw=2.5, label="Mean predicted flip probability")
        ax.set_yscale("log")
        r = k[n > 0] / n[n > 0]  # empty bins (e.g. pT < 10 GeV after a preselection) do not set the limits
        ax.set_ylim(min(r[r > 0].min(), np.nanmin(pr)) / 3, max(r.max(), np.nanmax(pr)) * 30)
        ax.set_xlabel(xl, fontsize=18)
        ax.set_ylabel("Charge-flip rate", fontsize=18)
        if edges[-1] > 100:
            logpt_axis(ax, 5, 1000)
        ax.legend(loc="upper right", fontsize=13, frameon=False)
        ratio_panel(ax, ctr, {"true": np.where(k > 0, k / np.maximum(n, 1), np.nan), "pred": pr}, "true", lambda _: "#5790fc",
                    lambda _: "-", "Predicted /\ntrue", xl, ylim=(0.5, 2))
        header(ax, "Prompt + tau", fs=15)
    f_, t_, _ = roc_curve(y, s)
    axs[1, 0].plot(t_, f_, color="#5790fc", lw=2.5, label=f"v5aux3 flip output (AUC {roc_auc_score(y, s):.4f})")
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_xlim(0, 1)
    axs[1, 0].set_ylim(1e-5, 1.5)
    axs[1, 0].grid(True, alpha=0.3)
    for (lab, col), (c, mk) in zip(FLAGS.items(), (("#e42536", "o"), ("#f89c20", "s"), ("#964a8b", "^"))):
        if col in d:
            tag = d[col].values < 0.5  # flag 0 = not consistent = flip candidate
            axs[1, 0].plot(tag[y].mean(), max(tag[~y].mean(), 1e-5), mk, color=c, ms=11, mec="k", label=lab)
    axs[1, 0].set_xlabel("Flipped electrons tagged as flip", fontsize=18)
    axs[1, 0].set_ylabel("Correct-charge electrons tagged as flip", fontsize=18)
    axs[1, 0].legend(loc="center left", fontsize=13, frameon=False)
    header(axs[1, 0], f"Prompt + tau, {y.sum()} flips", fs=15)
    pe = np.r_[0, np.logspace(-5, 0, 21)]
    i = np.clip(np.digitize(s, pe) - 1, 0, len(pe) - 2)
    n = np.bincount(i, minlength=len(pe) - 1)
    k = np.bincount(i, weights=y, minlength=len(pe) - 1)
    mp = np.bincount(i, weights=s, minlength=len(pe) - 1) / np.maximum(n, 1)
    ok = n >= 20
    axs[1, 1].errorbar(mp[ok], (k / np.maximum(n, 1))[ok], yerr=(np.sqrt(np.maximum(k, 1)) / np.maximum(n, 1))[ok], fmt="o", color="#5790fc")
    axs[1, 1].plot([1e-5, 1], [1e-5, 1], "k:", lw=1)
    axs[1, 1].set_xscale("log")
    axs[1, 1].set_yscale("log")
    axs[1, 1].set_xlim(1e-5, 1.5)
    axs[1, 1].set_ylim(1e-5, 1.5)
    axs[1, 1].set_xlabel("Mean predicted flip probability (bin)", fontsize=18)
    axs[1, 1].set_ylabel("True flip rate", fontsize=18)
    header(axs[1, 1], "Prompt + tau, calibration", fs=15)
    fig.tight_layout()
    save(fig, "chargeflip")


def main():
    df = load()
    pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
           & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    rocs(df, pre)
    regression(df)
    zmass(df)
    if EL:
        flip(df)


if __name__ == "__main__":
    main()
