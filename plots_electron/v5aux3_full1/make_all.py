"""All test plots of one model in subfolders (classification, regression and charge flip per sample x preselection, Z mass
per category, training curves). Reuses the functions of plots_muon/v5aux3_parts2024/make_plots.py / make_detail_plots.py.
    LEPTON=electron PRED=predict/<prefix>/epochN OUTDIR=plots_electron/v5aux3_full1/<name> \
        python plots_electron/v5aux3_full1/make_all.py [logs/<prefix>]
"""
import os
import subprocess
import sys

sys.path.insert(0, "plots_muon/v5aux3_parts2024")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_detail_plots as mdp  # noqa: E402
import make_plots as mp  # noqa: E402
import roc_selections as rs  # noqa: E402

ROOT = mp.OUT
TITLE = [""]
_save = mp.save


def save(fig, stem):
    if TITLE[0]:
        fig.suptitle(TITLE[0], fontsize=20, y=1.02)
    _save(fig, stem)


mp.save = mdp.save = save


BASE = ("Base selection (all plots): 5 < pT < 1000 GeV, |eta| < 2.5, true class from Lepton_genCategory 1-10 "
        "(prompt, tau, b, c, conversion, fake; ambiguous 11-14 removed).")
if not mp.EL:
    BASE = ("Base selection (all plots): 5 < pT < 1000 GeV, |eta| < 2.4, true class from Lepton_genCategory 1-10 "
            "(prompt, tau, b, c, fake; conversions 7-8 in fake; ambiguous 11-14 removed).")
PRE_FULL = {"none": "Preselection: none (base selection only).",
            "loose": "Preselection loose: pT > 10 GeV, |eta| < 2.4, miniPFRelIso_all < 0.4, |sip3d_sig| < 8, |dxy| < 0.05 cm, |dz| < 0.1 cm.",
            "tight": "Preselection tight: loose + miniPFRelIso_all < 0.1 and |sip3d_sig| < 4."}
TOPIC = {
    "classification": ("Classification: signal = true prompt + tau, background = true b, c, conversion, fake. ParT score = P(prompt) + P(tau). "
                       "'presel.' in a panel = loose preselection (" + PRE_FULL["loose"][20:] + ") Reference IDs (promptMVA, mvaIso, "
                       "mvaNoIso, mvaHZZIso, cut-based, HEEP, WPs): comparison only, never ParT inputs. Ratio panels: X / ParT or X / promptMVA as labelled; "
                       "where the reference has no background event, its efficiency is set to 1 / N(bkg), so the ratio is a lower bound there."),
    "regression": ("pT regression: prompt electrons with a gen match and target weight > 0. Target = log(gen pT / reco pT) for 3 gen definitions: "
                   "dressed, bare (after FSR), pre-FSR. Corrected pT = reco pT x exp(q50); quantiles q16 / q50 / q84 from the ParT head; "
                   "w68 = (p84 - p16) / 2."),
    "zee": ("Z->ee: DY only, events with exactly 2 prompt electrons (both with a gen match and target weight > 0), opposite charge; "
            "mass from (corrected) pT and reco eta, phi. Pair key (sample, luminosityBlock, event)."),
    "chargeflip": ("Charge flip: prompt + tau electrons with a gen match; flip = reco charge != gen charge. Score = predicted flip probability. "
                   "Working points: score threshold for a given correct-charge efficiency (inclusive), applied in all bins. "
                   "Charge-consistency flags (Lepton_isGsfScPixChargeConsistent = NanoAOD tightCharge >= 1, "
                   "Lepton_isGsfCtfScPixChargeConsistent = tightCharge == 2, Lepton_isGsfCtfChargeConsistent): flag 0 = flip candidate. "
                   "These 3 flags are also ParT inputs; the ParT is compared at the same inclusive correct-charge efficiency as each flag. "
                   "EGM-style figure (as arXiv:2012.06888 Fig. 6): efficiency = fraction of electrons passing (selective method = all 3 charges "
                   "agree; ParT = flip score below the threshold that keeps the same inclusive fraction), statistical errors only."),
}
HEAD = [""]


def into(sub, title, topic="", presel=""):
    mp.OUT = os.path.join(ROOT, sub)
    os.makedirs(mp.OUT, exist_ok=True)
    TITLE[0] = title
    mp.FOOTER[0] = "\n".join(x for x in (HEAD[0], BASE, PRE_FULL.get(presel, ""), TOPIC.get(topic, "")) if x)


def flip_wp(df):
    d = df[df["flip_label"] >= 0]
    y, s = d["flip_label"].values == 1, d["score_chargeflip"].values
    pt, aeta = d["Lepton_pt"].values, d["Lepton_eta"].abs().values
    edges = {"pt": np.array([5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 250, 1000]), "eta": np.linspace(0, 2.5, 11)}
    fig, axs = plt.subplots(2, 2, figsize=(17, 14))
    for eff, c in ((0.99, "#5790fc"), (0.995, "#e42536"), (0.999, "#f89c20")):
        thr = np.quantile(s[~y], eff)  # keep score < thr: correct-charge efficiency = eff (inclusive)
        for j, (x, k, xl) in enumerate(((pt, "pt", "Reconstructed $p_T$ [GeV]"), (aeta, "eta", r"Reconstructed $|\eta|$"))):
            e = edges[k]
            i = np.digitize(x, e) - 1
            rej = np.array([np.mean(s[(i == b) & y] >= thr) if ((i == b) & y).sum() >= 20 else np.nan for b in range(len(e) - 1)])
            keep = np.array([np.mean(s[(i == b) & ~y] < thr) if ((i == b) & ~y).sum() >= 20 else np.nan for b in range(len(e) - 1)])
            axs[0, j].stairs(100 * rej, e, color=c, lw=2.5, label=f"correct-charge eff. {100 * eff:.1f}% (incl.): rejects {100 * np.mean(s[y] >= thr):.1f}% of flips")
            axs[1, j].stairs(100 * keep, e, color=c, lw=2.5, label=f"{100 * eff:.1f}% (incl.)")
            axs[1, j].set_xlabel(xl, fontsize=17)
            if k == "pt":
                for a in axs[:, j]:
                    a.set_xscale("log")
    for a in axs[0]:
        a.set_ylabel("Rejected charge flips [%]", fontsize=17)
        a.legend(fontsize=11, frameon=False, loc="lower right")
    for a in axs[1]:
        a.set_ylabel("Correct-charge efficiency [%]", fontsize=17)
        a.set_ylim(90, 100.5)
        a.legend(fontsize=12, frameon=False, loc="lower left")
    for a in axs.flat:
        a.grid(alpha=0.3)
        mdp.header(a, "", fs=15)
    fig.tight_layout()
    save(fig, "chargeflip_working_points")


def flip_vs_flags(df):
    """Charge-consistency flags (NanoAOD tightCharge ingredients) against the ParT at the same inclusive correct-charge efficiency."""
    d = df[df["flip_label"] >= 0]
    flags = {k: c for k, c in mdp.FLAGS.items() if c in d}
    if not flags:
        return
    y, s = d["flip_label"].values == 1, d["score_chargeflip"].values
    pt, aeta = d["Lepton_pt"].values, d["Lepton_eta"].abs().values
    edges = {"pt": np.array([5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 250, 1000]), "eta": np.linspace(0, 2.5, 11)}
    fig, axs = plt.subplots(2, 2, figsize=(17, 14))
    rows = []
    for (lab, col), c in zip(flags.items(), ("#e42536", "#f89c20", "#964a8b")):
        keep_f = d[col].values > 0.5
        eff = keep_f[~y].mean()
        thr = np.quantile(s[~y], eff)
        keep_p = s < thr
        rows.append(dict(flag=col, label=lab, correct_charge_eff=eff, flag_flip_rejection=(~keep_f)[y].mean(),
                         part_flip_rejection_same_eff=(~keep_p)[y].mean(), n_flips=int(y.sum()), n_correct=int((~y).sum())))
        for j, (x, k, xl) in enumerate(((pt, "pt", "Reconstructed $p_T$ [GeV]"), (aeta, "eta", r"Reconstructed $|\eta|$"))):
            e = edges[k]
            i = np.digitize(x, e) - 1
            for keep, ls, who in ((keep_f, "--", "flag"), (keep_p, "-", "ParT, same incl. eff.")):
                rej = np.array([np.mean(~keep[(i == b) & y]) if ((i == b) & y).sum() >= 20 else np.nan for b in range(len(e) - 1)])
                kp = np.array([np.mean(keep[(i == b) & ~y]) if ((i == b) & ~y).sum() >= 20 else np.nan for b in range(len(e) - 1)])
                axs[0, j].stairs(100 * rej, e, color=c, ls=ls, lw=2.3, label=f"{lab}: {who}" if j == 0 else None)
                axs[1, j].stairs(100 * kp, e, color=c, ls=ls, lw=2.3)
            axs[1, j].set_xlabel(xl, fontsize=17)
            if k == "pt":
                for a in axs[:, j]:
                    a.set_xscale("log")
    axs[0, 0].legend(fontsize=10, frameon=False, loc="lower right")
    for a in axs[0]:
        a.set_ylabel("Rejected charge flips [%]", fontsize=17)
    for a in axs[1]:
        a.set_ylabel("Correct-charge efficiency [%]", fontsize=17)
        a.set_ylim(80, 100.5)
    for a in axs.flat:
        a.grid(alpha=0.3)
        mdp.header(a, "", fs=15)
    fig.tight_layout()
    save(fig, "chargeflip_vs_flags")
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(mp.OUT, "chargeflip_flags_table.csv"), index=False, float_format="%.5f")


def flip_egm_style(df):
    """As CMS EGM (arXiv:2012.06888, Fig. 6): efficiency of the selective method (GSF, CTF and SC-pixel charges agree =
    tightCharge 2) vs pT in barrel / endcap, with the ParT at the same inclusive efficiency; lower panel: misID rate of the
    passing electrons."""
    col = "Lepton_isGsfCtfScPixChargeConsistent"
    d = df[df["flip_label"] >= 0]
    if col not in d or len(d) < 100:
        return
    y, s = d["flip_label"].values == 1, d["score_chargeflip"].values
    sel = d[col].values > 0.5
    thr = np.quantile(s, sel.mean())  # ParT: keep the same fraction of all electrons
    par = s < thr
    pt, aeta = d["Lepton_pt"].values, d["Lepton_eta"].abs().values
    e = np.array([10, 20, 30, 50, 100, 200, 1000])
    ctr = np.sqrt(e[1:] * e[:-1])
    mdp.hep.style.use("CMS")
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 12), sharex=True, gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0})
    for reg, rm, c in (("Barrel |$\\eta$| < 1.479", aeta < 1.479, "#5790fc"), ("Endcap |$\\eta$| > 1.479", aeta >= 1.479, "#e42536")):
        i = np.digitize(pt, e) - 1
        for keep, mk, ls, who, dx in ((sel, "o", "--", "selective method (tightCharge = 2)", 0.97), (par, "s", "-", "ParT, same incl. efficiency", 1.03)):
            ef, ee, mi, me = [], [], [], []
            for b in range(len(ctr)):
                m = rm & (i == b)
                n, k = m.sum(), (keep & m).sum()
                ef.append(k / n if n else np.nan)
                ee.append(np.sqrt(max(k, 1) * max(n - k, 1) / n) / n if n else np.nan)
                f = (keep & m & y).sum()
                mi.append(f / k if k else np.nan)
                me.append(np.sqrt(max(f, 1)) / k if k else np.nan)
            a0.errorbar(ctr * dx, ef, yerr=ee, xerr=None, fmt=mk, ls=ls, color=c, label=f"{reg}: {who}")
            a1.errorbar(ctr * dx, mi, yerr=me, fmt=mk, ls=ls, color=c)
    a0.set_ylabel("Efficiency (passing fraction)", fontsize=17)
    a0.legend(fontsize=11, frameon=False, loc="lower left")
    a0.grid(alpha=0.3)
    mdp.header(a0, "", fs=15)
    a1.set_yscale("log")
    a1.set_ylabel("Charge misID rate\nof passing electrons", fontsize=15)
    a1.set_xscale("log")
    a1.set_xticks([10, 20, 30, 50, 100, 200, 500, 1000])
    a1.set_xticklabels(["10", "20", "30", "50", "100", "200", "500", "1000"])
    a1.set_xlabel("Reconstructed $p_T$ [GeV]", fontsize=17)
    a1.grid(alpha=0.3)
    save(fig, "chargeflip_egm_style")


def zee_categories(df):
    d = df[(df["sample"] == "dy") & df["prompt"] & (df["reg_weight_dressed"] > 0) & (df["reg_weight_prefsr"] > 0)]
    g = d.groupby(["file", "event_no"])
    n, nb = g["Lepton_pt"].transform("size"), g["Lepton_eta"].transform(lambda e: (e.abs() < 1.479).sum())
    for cat, k in (("BB", 2), ("BE", 1), ("EE", 0)):
        into(f"regression/zee_{cat}", f"DY, Z$\\to$ee, {cat} (barrel: |$\\eta$| < 1.479)", "zee", "none")
        mdp.zmass(d[(n == 2) & (nb == k)])


DF = {}


def task(t):
    """One plot folder (runs in a forked worker; DF is shared copy-on-write)."""
    df, pre = DF["df"], DF["pre"]
    kind = t[0]
    if kind == "classification":
        into("classification", "Classifier (sample and selection: see the text in each panel)", "classification", "")
        mp.classifier(df, pre["loose"])
        mdp.rocs(df, pre["loose"])
    elif kind == "by_selection":
        TITLE[0] = ""
        rs.main(df, os.path.join(ROOT, "classification", "by_selection"))
    elif kind in ("regression", "chargeflip"):
        sn, pn = t[1], t[2]
        sm = np.ones(len(df), bool) if sn == "all" else (df["sample"] == sn.lower()).values
        sub = df[sm & pre[pn]]
        into(f"{kind}/{sn}_{pn}", f"{sn if sn != 'all' else 'TT + DY'}, {rs.PRESEL_TXT[pn]}", kind, pn)
        if kind == "regression":
            mp.regression(sub)
            mdp.regression(sub)
        else:
            mdp.flip(sub)
            flip_wp(sub)
            flip_vs_flags(sub)
            flip_egm_style(sub)
    elif kind == "zee":
        into("regression/zee_all", "DY, Z$\\to$ee, all categories", "zee", "none")
        mdp.zmass(df)
        if mp.EL:
            zee_categories(df)
    return t


def main():
    import multiprocessing as mpr
    df = mp.load()
    pre = rs.presel(df)
    pred = os.path.normpath(os.environ["PRED"])
    model = os.environ.get("MODELDESC", f"{os.path.basename(os.path.dirname(pred))}, checkpoint {os.path.basename(pred)}")
    nd, nt = int((df["sample"] == "dy").sum()), int((df["sample"] == "tt").sum())
    HEAD[0] = (f"Model: {model}.\nTest: ParTSamples2024 electron Parquet, test slice event % 10 >= 9 (never used in training), "
               f"{os.environ.get('TESTDESC', 'batches *0')}. DY = DYto2E (2J MLL 10-50, 2J MLL > 50, 4J MLL 10-50): {nd} electrons; "
               f"TT = TTto2L2Nu + TTtoLNu2Q + TTto4Q: {nt} electrons (after the base selection).")
    if not mp.EL:  # muons: no charge-flip head, no ee categories; texts say muon / DYto2Mu
        for k in TOPIC:
            TOPIC[k] = TOPIC[k].replace("conversion, ", "").replace("electrons", "muons").replace("Z->ee", "Z->mumu")
        HEAD[0] = HEAD[0].replace("electron", "muon").replace("DYto2E", "DYto2Mu")
    rs.FOOT = lambda presel: "\n".join((HEAD[0], BASE, PRE_FULL[presel], TOPIC["classification"]))
    DF["df"], DF["pre"] = df, pre
    tasks = [("by_selection",), ("classification",), ("zee",)] + [(k, sn, pn) for k in ("regression", "chargeflip")
                                                                  for sn in ("all", "TT", "DY") for pn in ("none", "loose", "tight")]
    if not mp.EL:
        tasks = [t for t in tasks if t[0] != "chargeflip"]
    if os.environ.get("MA_TASKS"):  # e.g. MA_TASKS=zee: only these parts (comma list of task kinds)
        tasks = [t for t in tasks if t[0] in os.environ["MA_TASKS"].split(",")]
    with mpr.get_context("fork").Pool(int(os.environ.get("NPROC", 4))) as pool:  # memory, not CPU, limits the number
        for t in pool.imap_unordered(task, tasks):
            print("done", t, flush=True)
    if len(sys.argv) > 1 and not os.environ.get("MA_TASKS"):
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "plot_training_curves.py"), sys.argv[1],
                        os.path.join(ROOT, "training"), *sys.argv[2:3]], check=True)


if __name__ == "__main__":
    main()
