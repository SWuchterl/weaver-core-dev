"""Muon / electron (LEPTON=electron) v5aux3 (ParTSamples2024) test plots: ROCs vs the deployed scores, and the 3 pT regression targets.

Test slice: event % 10 >= 9 of tree_*0.root (TT task 261021_181650, DYto2Mu). Selection variables are read from the
trees and joined by (event, Lepton_pt, Lepton_eta). Run from the repo root:
    python plots_muon/v5aux3_parts2024/make_plots.py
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
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_auc_score, roc_curve

from weaver.utils.data.fileio import _glob_files

LEPTON = os.environ.get("LEPTON", "muon")
EL = LEPTON == "electron"
LN = "electrons" if EL else "muons"
# PRED=<predict dir> (Parquet test, yaml *_pqtest): selection variables are observers, no join; OUTDIR = plot folder
OUT = os.environ.get("OUTDIR") or os.path.join(os.getcwd(), f"plots_{LEPTON}", "v5aux3_parts2024")
os.makedirs(OUT, exist_ok=True)
P = os.environ.get("PRED") or f"predict/{LEPTON}_ParT_v5aux3.ddp2-bs1024-lr2p50e-04.nepoch20.parts2024.test1"
R = "root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024"
TREES = {"tt": f"{R}/TTtoLNu2Q*/*/261021_181650/0000/tree_*0.root", "dy": f"{R}/{'DYto2E' if EL else 'DYto2Mu'}*/*/*/0000/tree_*0.root"}
KEY = ["event_no", "Lepton_pt", "Lepton_eta"]
SEL_VARS = ["Lepton_miniPFRelIso_all", "Lepton_sip3d_sig", "Lepton_dxy", "Lepton_dz"]
CLASSES = ["prompt", "tau", "b", "c"] + (["conversion"] if EL else []) + ["fake"]
BKG_LABEL = ", ".join(c for c in CLASSES if c not in ("prompt", "tau"))
TARGETS = {"dressed": ("Lepton_genDressedPt", "dressed"), "bare": ("Lepton_genPt", "bare (after FSR)"),
           "prefsr": ("Lepton_genPreFSRPt", "pre-FSR")}
COLORS = {"v5aux3": "#5790fc", "PNet (deployed)": "#e42536", "promptMVA": "#964a8b", "mvaIso": "#000000", "mvaNoIso": "#9c9ca1"}
STYLE = {"v5aux3": "-", "PNet (deployed)": "--", "promptMVA": ":", "mvaIso": "-.", "mvaNoIso": "--"}
REF = "promptMVA" if EL else "PNet (deployed)"


def ref_scores(df):
    if EL:
        return {k: df[f"Lepton_ID_{k}"].values for k in ("promptMVA", "mvaIso", "mvaNoIso")}
    return {"PNet (deployed)": (df["Lepton_ID_PNet_prompt"] + df["Lepton_ID_PNet_tau"]).values,
            "promptMVA": df["Lepton_ID_promptMVA"].values}
TCOL = {"dressed": "#5790fc", "bare": "#e42536", "prefsr": "#f89c20"}


def read_tree(arg):
    i, f = arg
    t = uproot.open(f + f":ntuplizer_{LEPTON}/Events").arrays(["event", "Lepton_pt", "Lepton_eta", "Lepton_phi"] + SEL_VARS, library="np")
    m = t["event"] % 10 >= 9
    out = {v: t[v][m] for v in ["Lepton_pt", "Lepton_eta", "Lepton_phi"] + SEL_VARS}
    out["event_no"] = t["event"][m].astype(np.int64)
    out["file"] = np.full(m.sum(), i, np.int32)
    return pd.DataFrame(out)


def load():
    # PLOTCACHE=<dir>: cache outside OUT (e.g. local disk; AFS quota), name from the OUT path
    cache = (os.path.join(PLOTCACHE, os.path.abspath(OUT).strip("/").replace("/", "_") + "_joined.parquet")
             if PLOTCACHE else os.path.join(OUT, "joined.parquet"))
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    dfs = []
    for s, pat in TREES.items():
        if os.environ.get("PRED"):
            # one pred_<s><k>.root per sample (launcher test groups); MC run is 1 everywhere, so (k, lumi, event) is the event key
            parts = []
            for k, f in enumerate(sorted(glob.glob(f"{P}/pred_{s}[0-9].root"))):
                q = uproot.open(f)["Events"].arrays(library="pd").drop(columns="output")
                # extra test columns (fbrem, SC eta) from the friend files of the frozen test lists, if not observers
                fr = os.path.join(FRIENDS, os.path.basename(f)[5:-5] + ".parquet")
                if os.path.exists(fr):
                    fd = pd.read_parquet(fr)
                    new = [c for c in fd.columns if c not in q.columns]
                    if new:
                        q["event_no"], q["luminosityBlock"] = q["event_no"].astype(np.int64), q["luminosityBlock"].astype(np.int64)
                        n0 = len(q)
                        q = q.merge(fd[["event_no", "luminosityBlock", "Lepton_pt"] + new], on=["event_no", "luminosityBlock", "Lepton_pt"],
                                    how="left", validate="m:1")
                        print(f"  friend {os.path.basename(fr)}: {new}, {q[new[0]].notna().sum()} of {n0} matched")
                q["file"] = k * 10**7 + q["luminosityBlock"].astype(np.int64)
                parts.append(q)
                print(f"{s}: {len(q)} {LN} in {os.path.basename(f)}")
            if not parts:
                continue
            p = pd.concat(parts, ignore_index=True)
            p["event_no"] = p["event_no"].astype(np.int64)
            p["sample"] = s
            dfs.append(p)
            continue
        p = uproot.open(f"{P}/pred_{s}.root")["Events"].arrays(library="pd").drop(columns="output")
        p["event_no"] = p["event_no"].astype(np.int64)
        with ThreadPoolExecutor(16) as ex:
            tree = pd.concat(ex.map(read_tree, enumerate(sorted(_glob_files(pat)))))
        tree = tree.drop_duplicates(KEY, keep=False)
        n = len(p)
        p = p.merge(tree, on=KEY, how="inner", validate="m:1")
        print(f"{s}: {n} {LN} in the prediction file, {len(p)} joined to the trees")
        assert len(p) >= 0.999 * n
        p["sample"] = s
        dfs.append(p)
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(cache)
    return df


def label(ax, text):
    ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=20, fontstyle="italic")
    ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=20)
    ax.text(0.04, 0.95, text, transform=ax.transAxes, va="top", fontsize=16)


# caches (joined parquet, GB) on local disk, not on AFS: PLOTCACHE, else /scratch/<user>/plotcache if /scratch exists
PLOTCACHE = os.environ.get("PLOTCACHE") or (f"/scratch/{os.environ.get('USER', 'user')}/plotcache" if os.path.isdir("/scratch") else "")
if PLOTCACHE:
    os.makedirs(PLOTCACHE, exist_ok=True)
FRIENDS = os.environ.get("FRIENDS", "predict/test_friends_batchX0_20261026")  # see scripts/make_test_friends.py
FOOTER = [""]  # caption under every figure (model, test set, selections, definitions); set by the calling script


def add_footer(fig):
    if FOOTER[0]:
        import textwrap
        w = fig.get_size_inches()[0]
        fs = max(11, 0.5 * w)  # readable also on wide grids
        n = int(w * 72 / (0.52 * fs))  # characters per line
        txt = "\n".join(textwrap.fill(par, n) for par in FOOTER[0].split("\n"))
        fig.text(0.0, -0.005, txt, ha="left", va="top", fontsize=fs, color="#333333", linespacing=1.35)


def save(fig, stem):
    add_footer(fig)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{e}"), bbox_inches="tight", dpi=300 if e == "png" else None)
    plt.close(fig)


def ratio_panel(ax, x, curves, ref, col, ls, ylab, xlab, ylim=None, floor=0.0):
    """Split a ratio panel off the bottom of ax: curves[name] / curves[ref] on the common x grid (log scale).
    floor: lower limit of the reference (e.g. 1 / N_bkg), so that the ratio stays defined where the reference has 0 events
    (the ratio is then a lower bound). ylim None: automatic from all finite ratios."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    rax = make_axes_locatable(ax).append_axes("bottom", size="35%", pad=0.08, sharex=ax)
    den = np.maximum(curves[ref], floor)
    rs = {}
    for name, c in curves.items():
        r = np.where(den > 0, c / np.where(den > 0, den, 1), np.nan)
        r[(c <= 0) & (curves[ref] <= 0)] = np.nan
        rs[name] = r
        rax.plot(x, np.ones_like(x) if name == ref else r, color=col(name), ls=ls(name), lw=2.5 if name == ref else 2)
    if ylim is None:
        v = np.concatenate([r[np.isfinite(r) & (r > 0)] for r in rs.values()] + [np.ones(1)])
        ylim = (max(v.min() / 1.5, 1e-2), min(v.max() * 1.5, 1e4))
    rax.set_yscale("log")
    rax.set_ylim(*ylim)
    rax.grid(True, which="major", alpha=0.3)
    rax.set_ylabel(ylab, fontsize=14)
    rax.set_xlabel(xlab, fontsize=17)
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)
    return rax


def roc_figure(y, s, stem, title, bkg_label, xr=(0.7, 1.0)):
    hep.style.use("CMS")
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0})
    tpr = np.linspace(xr[0], xr[1], 600)
    curves = {}
    for name, sc in s.items():
        f_, t_, _ = roc_curve(y, sc)
        curves[name] = np.interp(tpr, t_, f_)
        ax.plot(tpr, curves[name], color=COLORS[name], ls=STYLE[name], lw=2, label=f"{name} (AUC {sk_auc(f_, t_):.4f})")
    ax.set_yscale("log")
    ax.set_ylim(min(c[c > 0].min() for c in curves.values()) / 2, 20)
    ax.set_ylabel(f"Background efficiency ({bkg_label})", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=15, frameon=False)
    ax.text(0.97, 0.05, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=16)
    label(ax, "")
    den = np.maximum(curves[REF], 1.0 / max((~y).sum(), 1))  # 1 event floor: ratio stays defined
    rs = [c / den for name, c in curves.items() if name != REF]
    for name, c in curves.items():
        rax.plot(tpr, np.ones_like(tpr) if name == REF else c / den, color=COLORS[name], ls=STYLE[name], lw=2)
    v = np.concatenate([r[np.isfinite(r) & (r > 0)] for r in rs] + [np.ones(1)])
    rax.set_yscale("log")
    rax.set_ylim(max(v.min() / 1.5, 1e-2), min(v.max() * 1.5, 1e4))
    rax.set_ylabel(f"Ratio to\n{REF.split()[0]}", fontsize=16)
    rax.set_xlabel("Signal efficiency (prompt + tau)", fontsize=20)
    rax.set_xlim(*xr)
    save(fig, stem)


def bkg_at(y, s, eff=0.9):
    f, t, _ = roc_curve(y, s)
    return np.interp(eff, t, f)


def classifier(df, pre):
    sig = (df["prompt"] | df["tau"]).values
    s = {"v5aux3": (df["score_prompt"] + df["score_tau"]).values, **ref_scores(df)}
    tt = (df["sample"] == "tt").values
    rows = []
    for stem, m, title in (("roc_promptTau_vs_rest_presel", pre, r"$t\bar{t}$ + DY, preselection"),
                           ("roc_promptTau_vs_rest_presel_TT", pre & tt, r"$t\bar{t}$ only, preselection"),
                           ("roc_promptTau_vs_rest_nosel", np.ones(len(df), bool), r"$t\bar{t}$ + DY, no preselection")):
        roc_figure(sig[m], {k: v[m] for k, v in s.items()}, stem, title, BKG_LABEL)
    for bkg, lab in (("fake", "fake"), ("b|c", "b, c")) + ((("conversion", "conversion"),) if EL else ()):
        b = np.zeros(len(df), bool)
        for c in bkg.split("|"):
            b |= df[c].values
        m = pre & tt & (sig | b)
        roc_figure(sig[m], {k: v[m] for k, v in s.items()}, f"roc_promptTau_vs_{bkg.replace('|', '')}_presel_TT",
                   r"$t\bar{t}$ only, preselection", lab)
    pt = df["Lepton_pt"].values
    for m, lab in ((pre, "presel, all"), (pre & tt, "presel, TT"), (pre & tt & (pt < 20), "presel, TT, pT<20"),
                   (pre & tt & (pt >= 20), "presel, TT, pT>=20")):
        y = sig[m]
        for name, sc in s.items():
            rows.append(dict(selection=lab, model=name, n_sig=int(y.sum()), n_bkg=int((~y).sum()), AUC=roc_auc_score(y, sc[m]),
                             bkg_at_90=bkg_at(y, sc[m]), bkg_rel_to_ref=bkg_at(y, sc[m]) / bkg_at(y, s[REF][m]) - 1))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "roc_table.csv"), index=False, float_format="%.5f")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    # accuracy and confusion (no selection)
    true = np.argmax(df[CLASSES].values, axis=1)
    pred = np.argmax(df[["score_" + c for c in CLASSES]].values, axis=1)
    print(f"{len(CLASSES)}-class accuracy (all, no selection):", f"{np.mean(true == pred):.5f}")
    print(pd.crosstab(pd.Series(np.array(CLASSES)[true], name="true"), pd.Series(np.array(CLASSES)[pred], name="pred"),
                      normalize="index").round(4))


def regression(df):
    w = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731
    edges = np.array([5, 8, 11, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 250, 500, 1000])
    ctr = np.sqrt(edges[1:] * edges[:-1])
    after = {}
    rows = []
    for tg, (gen, glab) in TARGETS.items():
        d = df[df[f"reg_weight_{tg}"] > 0]
        t = d[f"reg_target_{tg}"].values
        q16, q50, q84 = (d[f"reg_{tg}_{q}"].values for q in ("q16", "q50", "q84"))
        r = t - q50
        print(f"{tg}: {len(d)} prompt {LN}; log(gen/reco) median {np.median(t):+.5f} width {w(t):.5f} -> after q50 median "
              f"{np.median(r):+.5f} width {w(r):.5f}; fraction below q16/q50/q84 {np.mean(t < q16):.3f}/{np.mean(t < q50):.3f}/"
              f"{np.mean(t < q84):.3f}; |q50| at clamp (log 3): {np.mean(np.abs(q50) >= np.log(3) - 1e-4):.5f}")
        i = np.digitize(d[gen].values, edges) - 1
        a = np.full((len(ctr), 7), np.nan)
        for b in range(len(ctr)):
            m = i == b
            if m.sum() >= 30:
                a[b] = [np.median(t[m]), w(t[m]), np.median(r[m]), w(r[m]), np.mean(t[m] < q16[m]), np.mean(t[m] < q50[m]),
                        np.mean(t[m] < q84[m])]
                rows.append(dict(target=tg, lo=edges[b], hi=edges[b + 1], n=int(m.sum()), med_before=a[b, 0], width_before=a[b, 1],
                                 med_after=a[b, 2], width_after=a[b, 3], below_q16=a[b, 4], below_q50=a[b, 5], below_q84=a[b, 6]))
        after[tg] = a
        hep.style.use("CMS")
        fig, axs = plt.subplots(4, 1, figsize=(10, 15), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.55, 1], "hspace": 0})
        axs[0].stairs(a[:, 0], edges, color="k", lw=2, label="Before (reco $p_T$)")
        axs[0].stairs(a[:, 2], edges, color=TCOL[tg], lw=2.5, label="After q50 correction")
        axs[0].axhline(0, color="gray", lw=1)
        axs[0].set_ylim(min(np.nanmin(a[:, [0, 2]]), 0) - 0.0015, None)
        axs[0].set_ylabel("Median of\nlog(gen / reco)", fontsize=17)
        axs[0].legend(loc="lower right", fontsize=14, frameon=False)
        label(axs[0], f"Prompt {LN}, {glab} gen target")
        axs[1].stairs(a[:, 1], edges, color="k", lw=2)
        axs[1].stairs(a[:, 3], edges, color=TCOL[tg], lw=2.5)
        axs[1].set_ylabel("68% half width", fontsize=17)
        axs[1].set_ylim(0.0005, None)
        axs[2].stairs(a[:, 3] / a[:, 1], edges, color=TCOL[tg], lw=2.5)
        axs[2].axhline(1, color="gray", lw=1)
        axs[2].set_ylim(0.6, 1.15)
        axs[2].set_ylabel("Width\nafter / before", fontsize=15)
        for j, (q, ls) in enumerate(((0.16, ":"), (0.5, "--"), (0.84, "-."))):
            axs[3].stairs(a[:, 4 + j], edges, color=TCOL[tg], lw=2, ls=ls, label=f"below q{int(q * 100)}")
            axs[3].axhline(q, color="gray", lw=1, ls=ls)
        axs[3].set_ylim(0, 0.97)
        axs[3].set_ylabel("Fraction of targets", fontsize=17)
        axs[3].legend(loc="center left", bbox_to_anchor=(0.02, 0.67), ncol=3, fontsize=13, frameon=False)
        axs[3].set_xscale("log")
        axs[3].set_xticks([5, 10, 20, 50, 100, 200, 500, 1000])
        axs[3].set_xticklabels(["5", "10", "20", "50", "100", "200", "500", "1000"])
        axs[3].set_xlim(edges[0], edges[-1])
        axs[3].set_xlabel(f"Gen $p_T$ ({glab}) [GeV]", fontsize=20)
        save(fig, f"ptreg_{tg}_vs_genpt")
    hep.style.use("CMS")
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0})
    for tg, a in after.items():
        ax.stairs(a[:, 1], edges, color=TCOL[tg], lw=1.5, ls=":")
        ax.stairs(a[:, 3], edges, color=TCOL[tg], lw=2.5, label=f"{TARGETS[tg][1]}: after (dotted: before)")
        rax.stairs(a[:, 3] / a[:, 1], edges, color=TCOL[tg], lw=2.5)
    rax.axhline(1, color="gray", lw=1)
    rax.set_ylim(0.6, 1.15)
    rax.set_ylabel("After / before", fontsize=16)
    rax.set_xscale("log")
    rax.set_xticks([5, 10, 20, 50, 100, 200, 500, 1000])
    rax.set_xticklabels(["5", "10", "20", "50", "100", "200", "500", "1000"])
    rax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, None)
    ax.set_ylabel("68% half width of log(gen / reco)", fontsize=19)
    rax.set_xlabel("Gen $p_T$ of the target [GeV]", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=14, frameon=False)
    label(ax, f"Prompt {LN}")
    save(fig, "ptreg_width_3targets")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ptreg_table.csv"), index=False, float_format="%.5f")


def main():
    df = load()
    pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
           & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    print(f"{LN}: all", len(df), "| preselection", pre.sum(), "| class counts", {c: int(df[c].sum()) for c in CLASSES})
    classifier(df, pre)
    regression(df)


if __name__ == "__main__":
    main()
