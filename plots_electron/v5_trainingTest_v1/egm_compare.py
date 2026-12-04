"""Rough comparison of the v5aux pT regression with CMS EGM-22-001 (DRN vs Run-2 BDT, electron gun).
Prompt electrons of the test slice; truth = dressed gen pT (training target) and bare gen pT; EB / EE, R9 split at 0.96.
Metrics: sigma68 of reco/true, and the paper's Cruijff fit of the central 95% -> (sigma_L + sigma_R) / 2m.
Also: pT spectra of non-prompt electrons before / after the correction (sculpting check, paper Fig. 12).
Run from the repo root."""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
import uproot
from scipy.optimize import curve_fit

OUT = os.path.dirname(os.path.abspath(__file__))
D = "/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1"
P = "predict/electron_ParT_v5aux.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1"
TB = ["event", "Lepton_pt", "Lepton_eta", "Lepton_scEta", "Lepton_genPt", "Lepton_r9full", "Lepton_rho"]


def load():
    cache = os.path.join(OUT, "egm_compare.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    pr = []
    for s, pat in (("dy", "DYto2E"), ("qcd", "QCD"), ("tt", "TTtoLNu2Q")):
        a = uproot.open(f"{P}/pred_{s}.root")["Events"].arrays(
            ["event_no", "Lepton_pt", "Lepton_eta", "Lepton_genCategory", "Lepton_genDressedPt", "reg_q50"], library="pd")
        tr = []
        for f in sorted(glob.glob(f"{D}/{pat}*/*/*/0000/tree_*.root")):
            t = uproot.open(f)["ntuplizer_electron/Events"].arrays(TB, cut="event % 10 >= 9", library="pd")
            tr.append(t)
        t = pd.concat(tr, ignore_index=True).rename(columns={"event": "event_no"})
        m = a.merge(t, on=["event_no", "Lepton_pt", "Lepton_eta"], how="left", validate="many_to_one")
        print(s, len(a), "joined", m["Lepton_genPt"].notna().sum())
        pr.append(m)
    df = pd.concat(pr, ignore_index=True)
    df.to_parquet(cache)
    return df


def s68(x):
    return 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))


def cruijff(x, n, m, sl, sr, al, ar):
    d = x - m
    s, a = np.where(d < 0, sl, sr), np.where(d < 0, al, ar)
    return n * np.exp(-d * d / (2 * s * s + a * d * d))


def cruijff_res(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    h, e = np.histogram(x, np.linspace(lo, hi, 81))
    c = 0.5 * (e[1:] + e[:-1])
    p0 = [h.max(), np.median(x), s68(x), s68(x), 0.1, 0.1]
    try:
        p, _ = curve_fit(cruijff, c, h, p0=p0, sigma=np.sqrt(np.maximum(h, 1)), maxfev=20000,
                         bounds=([0, lo, 1e-5, 1e-5, 0, 0], [np.inf, hi, 1, 1, 5, 5]))
        return p[1], (p[2] + p[3]) / (2 * p[1])
    except RuntimeError:
        return np.nan, np.nan


def main():
    df = load()
    pr = df[(df["Lepton_genCategory"] <= 2) & (df["Lepton_genDressedPt"] > 0) & (df["Lepton_genPt"] > 0)].copy()
    pr["eb"] = pr["Lepton_scEta"].abs() < 1.479
    pr["pt_corr"] = pr["Lepton_pt"] * np.exp(pr["reg_q50"])
    edges = [5, 15, 25, 40, 60, 100, 200, 500]
    rows = []
    for reg, mreg in (("EB", pr["eb"]), ("EE", ~pr["eb"])):
        for r9n, mr9 in (("all", pr["Lepton_r9full"] > -1), ("lowR9", pr["Lepton_r9full"] < 0.96), ("highR9", pr["Lepton_r9full"] >= 0.96)):
            for truth in ("Lepton_genDressedPt", "Lepton_genPt"):
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = mreg & mr9 & (pr[truth] >= lo) & (pr[truth] < hi)
                    d = pr[m]
                    if len(d) < 200:
                        continue
                    r0, r1 = (d["Lepton_pt"] / d[truth]).values, (d["pt_corr"] / d[truth]).values
                    c0, c1 = cruijff_res(r0), cruijff_res(r1)
                    rows.append(dict(region=reg, r9=r9n, truth="dressed" if "Dressed" in truth else "bare", lo=lo, hi=hi, n=len(d),
                                     med_before=np.median(r0), med_after=np.median(r1), s68_before=s68(r0), s68_after=s68(r1),
                                     cr_m_before=c0[0], cr_m_after=c1[0], cr_res_before=c0[1], cr_res_after=c1[1]))
    t = pd.DataFrame(rows)
    t["s68_ratio"] = t["s68_after"] / t["s68_before"]
    t["cr_ratio"] = t["cr_res_after"] / t["cr_res_before"]
    t.to_csv(os.path.join(OUT, "egm_compare.csv"), index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # sculpting check: non-prompt classes, pT before / after
    hep.style.use("CMS")
    fig, axs = plt.subplots(1, 2, figsize=(20, 9))
    b = np.logspace(np.log10(5), 3, 41)
    for ax, (nm, cats) in zip(axs, (("Fake (codes 7-10)", (7, 8, 9, 10)), ("b, c, conversion (codes 3-6)", (3, 4, 5, 6)))):
        d = df[df["Lepton_genCategory"].isin(cats)]
        corr = d["Lepton_pt"] * np.exp(d["reg_q50"])
        h0, _, _ = ax.hist(d["Lepton_pt"], b, histtype="step", lw=2.5, color="#e42536", label="Uncorrected $p_T$")
        h1, _, _ = ax.hist(corr, b, histtype="step", lw=2.5, color="#5790fc", label=r"Corrected, $p_T \times e^{q_{50}}$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"Electron $p_T$ [GeV]", fontsize=20); ax.set_ylabel("Electrons", fontsize=20)
        ax.text(0.04, 0.95, f"{nm}, test slice, all samples\nmedian $q_{{50}}$ = {np.median(d['reg_q50']):+.4f}, "
                f"|$q_{{50}}$| > log 2: {np.mean(np.abs(d['reg_q50']) > np.log(2)):.2e}", transform=ax.transAxes, va="top", fontsize=15)
        ax.legend(loc="lower left", fontsize=15, frameon=False)
        print(nm, len(d), "median q50", np.median(d["reg_q50"]), "frac |q50|>log2", np.mean(np.abs(d["reg_q50"]) > np.log(2)))
    axs[0].text(0.0, 1.01, "Private work (CMS simulation)", transform=axs[0].transAxes, va="bottom", fontsize=18, fontstyle="italic")
    axs[1].text(1.0, 1.01, "2024 (13.6 TeV)", transform=axs[1].transAxes, ha="right", va="bottom", fontsize=18)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"ptreg_nonprompt_sculpting.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)


if __name__ == "__main__":
    main()
