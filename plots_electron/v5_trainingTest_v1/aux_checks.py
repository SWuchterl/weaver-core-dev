"""Checks of the v5aux heads (test slice), after CMS EGM-22-001. Run from the repo root.
1. Flip calibration: isotonic regression fitted on event_no % 20 == 9, evaluated on == 19 (both outside training).
2. pT resolution vs pileup (Lepton_rho), EB / EE, prompt, truth = dressed gen pT (uses egm_compare.parquet).
3. Z -> ee: DY test events, 2 prompt opposite-charge electrons; median and minimum 68.27 % interval of m_ee
   in 80-100 GeV (as EGM-22-001), uncorrected and corrected (pT x e^q50)."""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
import uproot
from sklearn.isotonic import IsotonicRegression

OUT = os.path.dirname(os.path.abspath(__file__))
P = "predict/electron_ParT_{}.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1"
RUNS = {"v5aux": "v5aux", "v5aux mdmm": "v5auxmdmm"}
D = "/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1"


def save(fig, stem):
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)
    plt.close(fig)


def header(ax0, ax1=None):
    ax0.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax0.transAxes, va="bottom", fontsize=18, fontstyle="italic")
    (ax1 or ax0).text(1.0, 1.01, "2024 (13.6 TeV)", transform=(ax1 or ax0).transAxes, ha="right", va="bottom", fontsize=18)


def bce(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return -np.mean(np.where(y, np.log(s), np.log(1 - s)))


def flip_calibration():
    pe = np.r_[0, np.logspace(-5, 0, 21)]
    hep.style.use("CMS")
    fig, axs = plt.subplots(1, 2, figsize=(20, 9))
    for ax, (name, run) in zip(axs, RUNS.items()):
        d = pd.concat([uproot.open(f"{P.format(run)}/pred_{s}.root")["Events"].arrays(
            ["event_no", "flip_label", "score_chargeflip"], library="pd") for s in ("dy", "qcd", "tt")], ignore_index=True)
        d = d[d["flip_label"] >= 0]
        fit, ev = d[d["event_no"] % 20 == 9], d[d["event_no"] % 20 == 19]
        iso = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit(fit["score_chargeflip"], fit["flip_label"])
        y, s0 = ev["flip_label"].values == 1, ev["score_chargeflip"].values
        s1 = iso.predict(s0)
        from sklearn.metrics import roc_auc_score
        print(f"{name}: fit {len(fit)} ({int(fit['flip_label'].sum())} flips), eval {len(ev)} ({int(y.sum())} flips); "
              f"BCE {bce(y, s0):.5f} -> {bce(y, s1):.5f}; AUC {roc_auc_score(y, s0):.5f} -> {roc_auc_score(y, s1):.5f}; "
              f"mean {s0.mean():.5f} -> {s1.mean():.5f} (true {y.mean():.5f}); isotonic steps {len(iso.X_thresholds_)}")
        for s, mk, lab, col in ((s0, "o", "raw", "#5790fc"), (s1, "s", "isotonic (fit on other half)", "#e42536")):
            i = np.clip(np.digitize(s, pe) - 1, 0, len(pe) - 2)
            n = np.bincount(i, minlength=len(pe) - 1); k = np.bincount(i, weights=y, minlength=len(pe) - 1)
            m = np.bincount(i, weights=s, minlength=len(pe) - 1) / np.maximum(n, 1)
            ok = n >= 20
            ax.errorbar(m[ok], (k / np.maximum(n, 1))[ok], yerr=(np.sqrt(np.maximum(k, 1)) / np.maximum(n, 1))[ok], fmt=mk, color=col, label=lab)
        ax.plot([1e-6, 1], [1e-6, 1], color="k", lw=1, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-6, 1.5); ax.set_ylim(1e-6, 30)
        ax.set_xlabel("Mean predicted flip probability (bin)", fontsize=20); ax.set_ylabel("True flip rate", fontsize=20)
        ax.text(0.04, 0.95, f"{name}, prompt + tau, test slice\nevaluated on event % 20 = 19", transform=ax.transAxes, va="top", fontsize=15)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.85), fontsize=15, frameon=False)
    header(axs[0], axs[1])
    save(fig, "flip_calibration_isotonic")


def s68(x):
    return 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))


def pileup():
    df = pd.read_parquet(os.path.join(OUT, "egm_compare.parquet"))
    pr = df[(df["Lepton_genCategory"] <= 2) & (df["Lepton_genDressedPt"] > 0)].copy()
    pr["eb"] = pr["Lepton_scEta"].abs() < 1.479
    t = np.log(pr["Lepton_genDressedPt"] / pr["Lepton_pt"]).values
    r = t - pr["reg_q50"].values
    edges = np.array([0, 10, 15, 20, 25, 30, 35, 40, 60])
    rows = []
    for reg in ("EB", "EE"):
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pr["eb"].values == (reg == "EB")) & (pr["Lepton_rho"].values >= lo) & (pr["Lepton_rho"].values < hi)
            if m.sum() < 200:
                continue
            rows.append(dict(region=reg, rho_lo=lo, rho_hi=hi, n=int(m.sum()), s68_before=s68(t[m]), s68_after=s68(r[m])))
    tab = pd.DataFrame(rows)
    tab["ratio"] = tab["s68_after"] / tab["s68_before"]
    tab.to_csv(os.path.join(OUT, "ptreg_vs_rho.csv"), index=False, float_format="%.5f")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    hep.style.use("CMS")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0})
    for reg, col in (("EB", "#5790fc"), ("EE", "#e42536")):
        x = tab[tab.region == reg]
        c = 0.5 * (x.rho_lo + x.rho_hi)
        ax.plot(c, x.s68_before, "o:", color=col, label=f"{reg}, uncorrected")
        ax.plot(c, x.s68_after, "s-", color=col, label=f"{reg}, corrected")
        bx.plot(c, x.ratio, "s-", color=col)
    ax.set_ylabel("68% half width of\nlog($p_T^{gen}$ / $p_T$)", fontsize=17); ax.set_ylim(0.001, 0.08)
    ax.legend(loc="upper left", ncol=2, fontsize=14, frameon=False)
    ax.text(0.97, 0.05, "Prompt, dressed gen lepton, test slice", transform=ax.transAxes, ha="right", fontsize=14)
    bx.set_ylabel("Corrected /\nuncorrected", fontsize=16); bx.set_ylim(0.6, 0.99)
    bx.set_xlabel(r"$\rho$ [GeV]", fontsize=20)
    header(ax)
    save(fig, "ptreg_vs_rho")


def min68(m):
    m = np.sort(m[(m > 80) & (m < 100)])
    k = int(np.ceil(0.6827 * len(m)))
    w = m[k - 1:] - m[:len(m) - k + 1]
    return np.median(m), w.min() if len(w) else np.nan, len(m)  # full width, as EGM-22-001


def zee():
    a = uproot.open(f"{P.format('v5aux')}/pred_dy.root")["Events"].arrays(
        ["event_no", "Lepton_pt", "Lepton_eta", "Lepton_charge", "Lepton_genCategory", "Lepton_genDressedPt", "reg_q50"], library="pd")
    t = pd.concat([uproot.open(f)["ntuplizer_electron/Events"].arrays(
        ["event", "Lepton_pt", "Lepton_eta", "Lepton_phi", "Lepton_scEta", "Lepton_r9full", "Lepton_genDressedEta", "Lepton_genDressedPhi"],
        cut="event % 10 >= 9", library="pd") for f in sorted(glob.glob(f"{D}/DYto2E*/*/*/0000/tree_*.root"))], ignore_index=True)
    d = a.merge(t.rename(columns={"event": "event_no"}), on=["event_no", "Lepton_pt", "Lepton_eta"], how="inner", validate="many_to_one")
    print("Z->ee: DY test electrons", len(a), "joined", len(d))
    d = d[(d["Lepton_genCategory"] <= 2) & (d["Lepton_pt"] > 15) & (d["Lepton_genDressedPt"] > 0)]
    d = d.sort_values(["event_no", "Lepton_pt"], ascending=[True, False]).groupby("event_no").head(2)
    g = d.groupby("event_no")
    d = d[g["Lepton_pt"].transform("size") == 2]
    d = d[d.groupby("event_no")["Lepton_charge"].transform("sum") == 0]
    e1, e2 = d.iloc[0::2].reset_index(drop=True), d.iloc[1::2].reset_index(drop=True)
    assert (e1["event_no"].values == e2["event_no"].values).all()

    def mass(pt1, eta1, phi1, pt2, eta2, phi2):
        return np.sqrt(2 * pt1 * pt2 * (np.cosh(eta1 - eta2) - np.cos(phi1 - phi2)))
    ang = (e1["Lepton_eta"], e1["Lepton_phi"], e2["Lepton_eta"], e2["Lepton_phi"])
    m0 = mass(e1["Lepton_pt"], ang[0], ang[1], e2["Lepton_pt"], ang[2], ang[3]).values
    m1 = mass(e1["Lepton_pt"] * np.exp(e1["reg_q50"]), ang[0], ang[1], e2["Lepton_pt"] * np.exp(e2["reg_q50"]), ang[2], ang[3]).values
    mg = mass(e1["Lepton_genDressedPt"], e1["Lepton_genDressedEta"], e1["Lepton_genDressedPhi"],
              e2["Lepton_genDressedPt"], e2["Lepton_genDressedEta"], e2["Lepton_genDressedPhi"]).values
    eb1, eb2 = e1["Lepton_scEta"].abs() < 1.479, e2["Lepton_scEta"].abs() < 1.479
    lr = (e1["Lepton_r9full"] < 0.96) & (e2["Lepton_r9full"] < 0.96)
    hr = (e1["Lepton_r9full"] >= 0.96) & (e2["Lepton_r9full"] >= 0.96)
    rows = []
    hep.style.use("CMS")
    fig, axs = plt.subplots(1, 2, figsize=(20, 9))
    for cat, m in (("all", np.ones(len(m0), bool)), ("EB-EB", (eb1 & eb2).values), ("EE-EE", (~eb1 & ~eb2).values),
                   ("EB-EB low R9", (eb1 & eb2 & lr).values), ("EB-EB high R9", (eb1 & eb2 & hr).values), ("EE-EE low R9", (~eb1 & ~eb2 & lr).values)):
        r = dict(category=cat, pairs=int(m.sum()))
        for lab, mm in (("uncorr", m0), ("corr", m1), ("gen dressed", mg)):
            med, w, n = min68(mm[m])
            r[f"median {lab}"], r[f"sigma68 {lab}"] = med, w
        rows.append(r)
    for ax, cat, m in zip(axs, ("EB-EB", "EE-EE"), ((eb1 & eb2).values, (~eb1 & ~eb2).values)):
        b = np.linspace(80, 100, 81)
        for mm, lab, col, ls in ((m0, "Uncorrected", "#e42536", ":"), (m1, r"Corrected ($p_T \times e^{q_{50}}$)", "#5790fc", "-")):
            med, w, _ = min68(mm[m])
            ax.hist(mm[m], b, histtype="step", lw=2.5, ls=ls, color=col, label=f"{lab}: median {med:.2f}, $\\sigma_{{68}}$ {w:.2f} GeV")
        ax.set_xlabel(r"$m_{ee}$ [GeV]", fontsize=20); ax.set_ylabel("Pairs / 0.25 GeV", fontsize=20)
        ax.text(0.04, 0.95, f"DY $\\to$ ee, test slice, {cat}", transform=ax.transAxes, va="top", fontsize=15)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=13, frameon=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
    header(axs[0], axs[1])
    save(fig, "zee_mass")
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "zee_mass.csv"), index=False, float_format="%.4f")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    flip_calibration()
    pileup()
    zee()
