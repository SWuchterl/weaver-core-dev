"""prompt+tau vs rest ROCs per sample (TT, DY, TT+DY) x preselection (none, loose, tight) x pT bin, ParT against the
reference electron IDs (curves: continuous scores; points: working points). Reads the joined.parquet that make_plots.py
wrote (PRED mode, yaml *_pqtest). Reference IDs are for comparison only, never inputs.
    python plots_electron/v5aux3_full1/roc_selections.py <plot folder with joined.parquet>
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
from sklearn.metrics import roc_curve

sys.path.insert(0, "plots_muon/v5aux3_parts2024")
import make_plots  # noqa: E402
from make_plots import add_footer, ratio_panel  # noqa: E402

FOOT = None  # function presel -> caption (set by make_all.py)

def presel(df):
    pt, aeta = df["Lepton_pt"].values, df["Lepton_eta"].abs().values
    loose = ((pt > 10) & (aeta < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4) & (df["Lepton_sip3d_sig"].abs() < 8)
             & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    return {"none": np.ones(len(df), bool), "loose": loose,
            "tight": loose & (df["Lepton_miniPFRelIso_all"] < 0.1).values & (df["Lepton_sip3d_sig"].abs() < 4).values}


PRESEL_TXT = {"none": "no preselection",
              "loose": "loose presel. (pT>10 GeV, |eta|<2.4, miniIso<0.4, |sip3d|<8, |dxy|<0.05 cm, |dz|<0.1 cm)",
              "tight": "tight presel. (loose + miniIso<0.1, |sip3d|<4)"}
PTBINS = [(5, 1000), (5, 10), (10, 20), (20, 35), (35, 50), (50, 100), (100, 1000)]
COL = {"ParT v5aux3": "#5790fc", "promptMVA": "#964a8b", "mvaIso": "#000000", "mvaNoIso": "#9c9ca1", "mvaHZZIso": "#f89c20"}
LS = {"ParT v5aux3": "-", "promptMVA": ":", "mvaIso": "-.", "mvaNoIso": "--", "mvaHZZIso": (0, (5, 1, 1, 1))}


def main(df, OUT):
    os.makedirs(OUT, exist_ok=True)
    pt = df["Lepton_pt"].values
    PRESEL = presel(df)
    SAMPLES = {"TT": (df["sample"] == "tt").values, "DY": (df["sample"] == "dy").values, "TT+DY": np.ones(len(df), bool)}
    sig = (df["prompt"] | df["tau"]).values
    CURVES = {"ParT v5aux3": (df["score_prompt"] + df["score_tau"]).values}
    for k in ("promptMVA", "mvaIso", "mvaNoIso", "mvaHZZIso"):
        if f"Lepton_ID_{k}" in df:
            CURVES[k] = df[f"Lepton_ID_{k}"].values
    WPS = {}
    if "Lepton_ID_cutBased" in df:
        for i, n in enumerate(("veto", "loose", "medium", "tight"), 1):
            WPS[f"cutBased {n}"] = (df["Lepton_ID_cutBased"].values >= i, "#e42536", "osv^"[i - 1])
    for k, c, m in (("cutBasedHEEP", "#a96b59", "*"), ("mvaIso_WP80", "#000000", "D"), ("mvaIso_WP90", "#000000", "d"),
                    ("mvaIso_WPHZZ", "#f89c20", "P"), ("mvaNoIso_WP80", "#9c9ca1", "D"), ("mvaNoIso_WP90", "#9c9ca1", "d")):
        if f"Lepton_ID_{k}" in df:
            WPS[k] = (df[f"Lepton_ID_{k}"].values > 0.5, c, m)
    rows = []
    hep.style.use("CMS")
    for sname, smask in SAMPLES.items():
        for pname, pmask in PRESEL.items():
            fig, axs = plt.subplots(2, 4, figsize=(32, 15))
            for ax, (lo, hi) in zip(axs.flat, PTBINS):
                m = smask & pmask & (pt >= lo) & (pt < hi)
                y = sig[m]
                if y.sum() < 50 or (~y).sum() < 50:
                    ax.text(0.5, 0.5, f"{lo}-{hi} GeV: too few electrons", transform=ax.transAxes, ha="center", fontsize=16)
                    ax.axis("off")
                    continue
                grid, cur, R = np.linspace(0.5, 1, 300), {}, {}
                for k, s in CURVES.items():
                    f, t, _ = roc_curve(y, s[m])  # one sort per curve; AUC and working points from the same curve
                    R[k] = (f, t)
                    cur[k] = np.interp(grid, t, f)
                    auc = sk_auc(f, t)
                    ax.plot(t, f, color=COL[k], ls=LS[k], lw=2.3, label=f"{k} (AUC {auc:.4f})")
                    rows.append(dict(sample=sname, presel=pname, pt_lo=lo, pt_hi=hi, n_sig=int(y.sum()), n_bkg=int((~y).sum()),
                                     id=k, kind="curve", AUC=auc, sig_eff=0.9, bkg_eff=float(np.interp(0.9, t, f)), part_bkg_same_sig=np.nan))
                pf, pt_ = R["ParT v5aux3"]
                for r in rows[-len(CURVES):]:
                    r["part_bkg_same_sig"] = float(np.interp(0.9, pt_, pf))
                for k, (w, c, mk) in WPS.items():
                    se, be = w[m][y].mean(), w[m][~y].mean()
                    ax.plot(se, max(be, 1e-5), mk, color=c, ms=11, mec="k", mew=0.8, label=k, ls="none")
                    rows.append(dict(sample=sname, presel=pname, pt_lo=lo, pt_hi=hi, n_sig=int(y.sum()), n_bkg=int((~y).sum()),
                                     id=k, kind="WP", AUC=np.nan, sig_eff=se, bkg_eff=be,
                                     part_bkg_same_sig=float(np.interp(se, R["ParT v5aux3"][1], R["ParT v5aux3"][0]))))
                ax.set_yscale("log")
                ax.set_xlim(0.5, 1)
                ax.set_ylim(1e-4, 1.5)
                ax.grid(alpha=0.3)
                ax.set_xlabel("Signal efficiency (prompt + tau)", fontsize=17)
                ax.set_ylabel("Background efficiency", fontsize=17)
                ax.legend(loc="upper left", fontsize=10, frameon=False, ncol=2)
                rax = ratio_panel(ax, grid, cur, "ParT v5aux3", COL.get, LS.get, "Ratio to ParT", "Signal efficiency (prompt + tau)",
                                   floor=1.0 / max((~y).sum(), 1))
                for k, (w, c, mk) in WPS.items():
                    se, be = w[m][y].mean(), w[m][~y].mean()
                    pb = float(np.interp(se, R["ParT v5aux3"][1], R["ParT v5aux3"][0]))
                    if pb > 0 and be > 0:
                        rax.plot(se, be / pb, mk, color=c, ms=9, mec="k", mew=0.8)
                ax.text(0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, fontsize=14, fontstyle="italic", va="bottom")
                ax.text(1, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, fontsize=14, ha="right", va="bottom")
                ax.text(0.97, 0.04, f"{sname}, {lo} $\\leq p_T$ < {hi} GeV\n{int(y.sum())} sig., {int((~y).sum())} bkg.",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
            axs.flat[-1].axis("off")
            axs.flat[-1].text(0.02, 0.9, f"{sname}\n{PRESEL_TXT[pname]}\nfirst panel: all $p_T$", transform=axs.flat[-1].transAxes,
                              fontsize=16, va="top")
            fig.tight_layout()
            stem = f"roc_sel_{sname.replace('+', '')}_{pname}"
            if FOOT:
                make_plots.FOOTER[0] = FOOT(pname)
            add_footer(fig)
            for e in ("png", "pdf"):
                fig.savefig(os.path.join(OUT, f"{stem}.{e}"), dpi=100, bbox_inches="tight")
            plt.close(fig)
    tab = pd.DataFrame(rows)
    tab["part_over_id"] = tab["part_bkg_same_sig"] / tab["bkg_eff"]
    tab.to_csv(os.path.join(OUT, "roc_selections_table.csv"), index=False, float_format="%.5f")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(tab[(tab.pt_lo == 5) & (tab.pt_hi == 1000)].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main(pd.read_parquet(os.path.join(sys.argv[1], "joined.parquet")), sys.argv[1])
