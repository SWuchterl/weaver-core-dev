"""ROCs of the v5 test trainings (trainingTest_v1, held-out event % 10 >= 9) vs the deployed scores in the trees.

All curves use the same electrons. The selection variables are not in the prediction files, so they are read from
the trees and joined by (event, Lepton_pt, Lepton_eta). Run from the repo root:
    python plots_electron/v5_trainingTest_v1/make_plots.py
"""
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
import uproot
from sklearn.metrics import roc_auc_score, roc_curve

OUT = os.path.dirname(os.path.abspath(__file__))
D = "/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1"
SAMPLES = {"dy": "DYto2E", "qcd": "QCD", "tt": "TTtoLNu2Q"}
B = "predict/electron_ParT_v5.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1."
RUNS = {"v5": B + "test1", "v5 seed B": B + "seedB", "v5aux": B.replace("_v5.", "_v5aux.") + "test1",
        "ECAL only": B + "ecal.test1", "R0": B + "r0.test1", "v2base": B.replace("_v5.", "_v2base.") + "test1",
        "v5, 50% data": B + "half", "v2base, 50% data": B.replace("_v5.", "_v2base.") + "half",
        "v2base seed B": B.replace("_v5.", "_v2base.") + "seedB", "v2base noLT": B.replace("_v5.", "_v2base.") + "noLT",
        "v5 noES": B + "noes.test1", "S": B.replace("_v5.", "_S.") + "test1", "v5 long": B + "long",
        "v6": B.replace("_v5.", "_v6.") + "test1", "v5aux mdmm": B.replace("_v5.", "_v5auxmdmm.") + "test1",
        "v5aux TT v3": B.replace("_v5.", "_v5aux.").replace("trainingTest_v1.", "fromjules_v3.") + "test1",
        "v5aux DSCB": B.replace("_v5.", "_v5auxdscb.") + "test1"}
CLASSES = ["prompt", "tau", "b", "c", "conversion", "fake"]
KEY = ["event_no", "Lepton_pt", "Lepton_eta"]
# Lepton_sip3d in these trees is the 3D IP in cm; the significance (as in the old notebook cut) is Lepton_sip3d_sig
SEL_VARS = ["Lepton_miniPFRelIso_all", "Lepton_sip3d_sig", "Lepton_dxy", "Lepton_dz"]
COLORS = {"v5": "#5790fc", "v5 seed B": "#7a21dd", "v5aux": "#9c9ca1", "R0": "#f89c20", "ParTLL (deployed)": "#e42536",
          "promptMVA": "#964a8b", "mvaIso": "#000000", "ECAL only": "#7a21dd", "v2base": "#9c9ca1",
          "v5, 50% data": "#5790fc", "v2base, 50% data": "#9c9ca1",
          "v2base seed B": "#9c9ca1", "v2base noLT": "#f89c20", "v5 noES": "#228b22", "S": "#000000", "v5 long": "#228b22", "v6": "#e76300", "v5aux mdmm": "#9c9ca1", "v5aux TT v3": "#e42536", "v5aux DSCB": "#964a8b"}
STYLE = {"v5": "-", "v5 seed B": "-.", "v5aux": "--", "R0": "-", "ParTLL (deployed)": "--", "promptMVA": ":", "mvaIso": ":",
         "ECAL only": "-", "v2base": "-", "v5, 50% data": ":", "v2base, 50% data": ":", "v2base seed B": "-.", "v2base noLT": "-", "v5 noES": "-", "S": "-", "v5 long": "--", "v6": "-", "v5aux mdmm": ":", "v5aux TT v3": "-", "v5aux DSCB": "-."}
# at most 6 curves per figure; mvaIso only in the table
# model ladder, same main stage and data: crystals as tokens / clusters as tokens / + ECAL encoder / + HCAL, ES
PLOTTED = ["v5", "ECAL only", "R0", "v2base", "ParTLL (deployed)"]
# data scaling: full (13.5 M training electrons) vs 50% (same steps, same test slice)
S_CMP = ["S", "v6", "v5", "v5 seed B", "v2base", "ParTLL (deployed)"]
SEEDS = ["v5", "v5 seed B", "v2base", "v2base seed B", "v2base noLT", "ParTLL (deployed)"]
SCALING = ["v5", "v5, 50% data", "v2base", "v2base, 50% data", "ParTLL (deployed)"]
REF = "ParTLL (deployed)"


def read_tree(f):
    t = uproot.open(f + ":ntuplizer_electron/Events").arrays(
        ["event", "Lepton_pt", "Lepton_eta", "Lepton_genCategory"] + SEL_VARS, library="np")
    k = t["Lepton_genCategory"]
    m = (t["Lepton_pt"] > 5) & (t["Lepton_pt"] < 1000) & (np.abs(t["Lepton_eta"]) < 2.5) & (k >= 1) & (k <= 10) & (t["event"] % 10 >= 9)
    out = {v: t[v][m] for v in ["Lepton_pt", "Lepton_eta"] + SEL_VARS}
    out["event_no"] = t["event"][m].astype(np.int64)
    return pd.DataFrame(out)


def load():
    cache = os.path.join(OUT, "joined.parquet")
    if os.path.exists(cache):
        df = pd.read_parquet(cache)
        if all(f"{r}_prompt" in df for r in RUNS):
            return df
    dfs = []
    for s, pat in SAMPLES.items():
        with ThreadPoolExecutor(8) as ex:
            tree = pd.concat(ex.map(read_tree, sorted(glob.glob(f"{D}/{pat}*/*/*/0000/tree_*.root"))))
        base = None
        for run, d in RUNS.items():
            p = uproot.open(f"{d}/pred_{s}.root")["Events"].arrays(
                KEY + CLASSES + ["score_" + c for c in CLASSES] + (
                    ["Lepton_ID_ParTLL_prompt", "Lepton_ID_ParTLL_tau", "Lepton_ID_promptMVA", "Lepton_ID_mvaIso",
                     "Lepton_ID_mvaNoIso", "Lepton_genCategory"] if base is None else []), library="pd")
            p["event_no"] = p["event_no"].astype(np.int64)
            p = p.rename(columns={"score_" + c: f"{run}_{c}" for c in CLASSES})
            if base is None:
                base = p
            else:
                base = base.merge(p[KEY + [f"{run}_{c}" for c in CLASSES]], on=KEY, how="inner", validate="1:1")
        n = len(base)
        base = base.merge(tree, on=KEY, how="inner", validate="1:1")
        assert len(base) == n, f"{s}: {n - len(base)} electrons not matched to the trees"
        base["sample"] = s
        dfs.append(base)
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(cache)
    return df


def scores(df):
    """Prompt-like score per model: prompt + tau for the classifiers, the raw MVA for the others."""
    s = {run: (df[f"{run}_prompt"] + df[f"{run}_tau"]).values for run in RUNS}
    s[REF] = (df["Lepton_ID_ParTLL_prompt"] + df["Lepton_ID_ParTLL_tau"]).values
    s["promptMVA"] = df["Lepton_ID_promptMVA"].values
    s["mvaIso"] = df["Lepton_ID_mvaIso"].values
    return s


def bkg_at(y, s, eff=0.9):
    f, t, _ = roc_curve(y, s)
    return np.interp(eff, t, f)


def roc_figure(y, s, stem, title, sig_label, bkg_label, xr=(0.7, 1.0)):
    hep.style.use("CMS")
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0})
    tpr = np.linspace(xr[0], xr[1], 600)
    curves = {}
    for name, sc in s.items():
        f_, t_, _ = roc_curve(y, sc)
        curves[name] = np.interp(tpr, t_, f_)
        ax.plot(tpr, curves[name], color=COLORS[name], ls=STYLE[name], lw=2,
                label=f"{name} (AUC {roc_auc_score(y, sc):.4f})")
    ax.set_yscale("log")
    lo = min(c[c > 0].min() for c in curves.values())
    ax.set_ylim(lo / 2, 20)
    ax.set_ylabel(f"Background efficiency ({bkg_label})", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=15, frameon=False)
    ax.text(0.97, 0.05, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=16)
    ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=20,
            fontstyle="italic")
    ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=20)
    for name, c in curves.items():
        if name != REF:
            rax.plot(tpr, c / curves[REF], color=COLORS[name], ls=STYLE[name], lw=2)
    rax.axhline(1, color="k", lw=1)
    rax.set_yscale("log")
    rax.set_ylim(0.2, 5)
    rax.set_yticks([0.3, 1, 3])
    rax.set_yticklabels(["0.3", "1", "3"])
    rax.set_ylabel(f"Ratio to\n{REF.split()[0]}", fontsize=16)
    rax.set_xlabel(f"Signal efficiency ({sig_label})", fontsize=20)
    rax.set_xlim(*xr)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)
    plt.close(fig)


def paired_table(df, mask, label):
    y = (df["prompt"] | df["tau"]).values[mask]
    s = {k: v[mask] for k, v in scores(df).items()}
    rng = np.random.default_rng(1)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(30)]
    ref, v5 = s[REF], s["v5"]
    a5 = roc_auc_score(y, v5)
    rows = []
    for name, sc in s.items():
        rows.append(dict(selection=label, model=name, n_sig=int(y.sum()), n_bkg=int((~y).sum()), AUC=roc_auc_score(y, sc),
                         bkg_at_90=bkg_at(y, sc),
                         bkg_rel_to_ParTLL=bkg_at(y, sc) / bkg_at(y, ref) - 1,
                         err1=np.std([bkg_at(y[i], sc[i]) / bkg_at(y[i], ref[i]) for i in boots]),
                         bkg_rel_to_v5=bkg_at(y, sc) / bkg_at(y, v5) - 1,
                         err2=np.std([bkg_at(y[i], sc[i]) / bkg_at(y[i], v5[i]) for i in boots]),
                         dAUC_to_v5=roc_auc_score(y, sc) - a5,
                         err3=np.std([roc_auc_score(y[i], sc[i]) - roc_auc_score(y[i], v5[i]) for i in boots])))
    return rows


def summary_figure(tab):
    """Background at 90% signal efficiency relative to v5, per model and pT bin (paired bootstrap errors)."""
    models = ["S", "v6", "v5 long", "v5 seed B", "v5aux", "v5aux mdmm", "v5aux TT v3", "v5aux DSCB", "v2base", "v2base seed B", "v5 noES", "ECAL only", "R0", "v2base noLT", "v5, 50% data",
              "v2base, 50% data", "ParTLL (deployed)"]
    sels = [("presel, TT", "all $p_T$", "o", "#000000"), ("presel, TT, pT<20", "$p_T$ < 20 GeV", "s", "#5790fc"),
            ("presel, TT, pT>=20", r"$p_T \geq$ 20 GeV", "^", "#e42536")]
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(13, 11))
    y = np.arange(len(models))[::-1]
    for j, (sel, lab, mk, col) in enumerate(sels):
        t = tab[tab.selection == sel].set_index("model")
        ax.errorbar(100 * t.loc[models, "bkg_rel_to_v5"], y + (1 - j) * 0.22, xerr=100 * t.loc[models, "err2"], fmt=mk,
                    color=col, ms=9, capsize=3, label=lab)
    ax.axvline(0, color="k", lw=1)
    s = tab[(tab.selection == "presel, TT") & (tab.model == "v5 seed B")]["bkg_rel_to_v5"].iloc[0]
    ax.axvspan(-100 * abs(s), 100 * abs(s), color="#dddddd", zorder=0, label="v5 seed difference (all $p_T$)")
    ax.set_yticks(y, models, fontsize=17)
    ax.minorticks_off()
    ax.set_xlabel("Background efficiency at 90% signal efficiency,\nrelative to v5 [%]", fontsize=19)
    ax.set_ylim(-0.7, len(models) + 0.6)
    ax.legend(loc="upper right", fontsize=15, frameon=False, ncol=2)
    ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=20, fontstyle="italic")
    ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=20)
    ax.text(0.02, 0.97, r"$t\bar{t}$, preselection, prompt + tau vs rest", transform=ax.transAxes, va="top", fontsize=16)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"summary_bkg90_vs_v5.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)
    plt.close(fig)


def main():
    df = load()
    pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
           & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    sig = (df["prompt"] | df["tau"]).values
    tt = (df["sample"] == "tt").values
    s_all = scores(df)
    print("electrons: all", len(df), "| preselection", pre.sum(), "| preselection + TT", (pre & tt).sum())
    for stem, m, title in (("roc_promptTau_vs_rest_presel", pre, "All samples, preselection"),
                           ("roc_promptTau_vs_rest_presel_TT", pre & tt, r"$t\bar{t}$ only, preselection"),
                           ("roc_promptTau_vs_rest_nosel", np.ones(len(df), bool), "All samples, no preselection")):
        roc_figure(sig[m], {k: s_all[k][m] for k in PLOTTED}, stem, title, "prompt + tau", "b, c, conversion, fake")
    for bkg, lab in (("fake", "fake"), ("b|c", "b, c"), ("conversion", "conversion")):
        b = np.zeros(len(df), bool)
        for c in bkg.split("|"):
            b |= df[c].values
        m = pre & tt & (sig | b)
        roc_figure(sig[m], {k: s_all[k][m] for k in PLOTTED}, f"roc_promptTau_vs_{bkg.replace('|', '')}_presel_TT",
                   r"$t\bar{t}$ only, preselection", "prompt + tau", lab)
    for stem, m, lab, bl in (("scaling_roc_promptTau_vs_rest_presel_TT", pre & tt, "b, c, conversion, fake", None),
                             ("scaling_roc_promptTau_vs_fake_presel_TT", pre & tt & (sig | df["fake"].values), "fake", None)):
        roc_figure(sig[m], {k: s_all[k][m] for k in SCALING}, stem, r"$t\bar{t}$ only, preselection", "prompt + tau", lab)
    m = pre & tt
    roc_figure(sig[m], {k: s_all[k][m] for k in SEEDS}, "seeds_noLT_roc_promptTau_vs_rest_presel_TT",
               r"$t\bar{t}$ only, preselection", "prompt + tau", "b, c, conversion, fake")
    for stem, mm, lab in (("S_roc_promptTau_vs_rest_presel_TT", pre & tt, "b, c, conversion, fake"),
                          ("S_roc_promptTau_vs_fake_presel_TT", pre & tt & (sig | df["fake"].values), "fake")):
        roc_figure(sig[mm], {k: s_all[k][mm] for k in S_CMP}, stem, r"$t\bar{t}$ only, preselection", "prompt + tau", lab)
    rows = []
    for m, lab in ((pre, "presel, all"), (pre & tt, "presel, TT"), (pre & tt & (df["Lepton_pt"].values < 20), "presel, TT, pT<20"),
                   (pre & tt & (df["Lepton_pt"].values >= 20), "presel, TT, pT>=20")):
        rows += paired_table(df, m, lab)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "paired_table.csv"), index=False, float_format="%.5f")
    summary_figure(tab)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
