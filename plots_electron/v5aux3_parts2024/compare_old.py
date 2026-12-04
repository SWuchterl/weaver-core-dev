"""v5aux3 (ParTSamples2024) vs the old electron models, all evaluated on the same ParTSamples2024 test electrons
(old models with their own yaml: scripts/run_old_electron_on_parts2024.sh). Run from the repo root after
LEPTON=electron python plots_muon/v5aux3_parts2024/make_plots.py (that makes the joined cache):
    python plots_electron/v5aux3_parts2024/compare_old.py
"""
import os
import sys

os.environ["LEPTON"] = "electron"
sys.path.insert(0, "plots_muon/v5aux3_parts2024")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import uproot  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from make_plots import CLASSES, KEY, OUT, load, save  # noqa: E402

B = "predict/electron_ParT_{}.ddp2-bs1024-lr2p50e-04.nepoch20.{}.test1.on_parts2024"
OLD = {"run A (v5aux, TT v3)": B.format("v5aux", "fromjules_v3"), "v5aux": B.format("v5aux", "trainingTest_v1"),
       "v5": B.format("v5", "trainingTest_v1")}
MODELS = ["v5aux3"] + list(OLD) + ["promptMVA"]
COL = {"v5aux3": "#5790fc", "run A (v5aux, TT v3)": "#e42536", "v5aux": "#f89c20", "v5": "#9c9ca1", "promptMVA": "#964a8b"}
LS = {"v5aux3": "-", "run A (v5aux, TT v3)": "-", "v5aux": "--", "v5": "-.", "promptMVA": ":"}
W68 = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731


def joined():
    cache = os.path.join(OUT, "compare_old.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = load()
    for name, d in OLD.items():
        parts = []
        for s in ("tt", "dy"):
            t = uproot.open(f"{d}/pred_{s}.root")["Events"]
            cols = KEY + ["score_" + c for c in CLASSES] + [k for k in ("score_chargeflip", "reg_q16", "reg_q50", "reg_q84") if k in t.keys()]
            p = t.arrays(cols, library="pd")
            p["event_no"] = p["event_no"].astype(np.int64)
            parts.append(p)
        p = pd.concat(parts, ignore_index=True).rename(columns={c: f"{name}:{c}" for c in cols if c not in KEY})
        n = len(df)
        df = df.merge(p, on=KEY, how="inner", validate="1:1")
        print(f"{name}: {len(p)} electrons, {len(df)} of {n} joined")
        assert len(df) == n
    df.to_parquet(cache)
    return df


def score(df, m, c="prompt+tau"):
    if m == "promptMVA":
        return df["Lepton_ID_promptMVA"].values
    pre = "" if m == "v5aux3" else f"{m}:"
    return (df[f"{pre}score_prompt"] + df[f"{pre}score_tau"]).values


def bkg_at(y, s, eff=0.9):
    f, t, _ = roc_curve(y, s)
    return np.interp(eff, t, f)


def roc_grid(df, panels, stem):
    hep.style.use("CMS")
    nc = (len(panels) + 1) // 2
    fig, axs = plt.subplots(2, nc, figsize=(8 * nc, 15))
    for ax, (text, m, y, blab) in zip(axs.flat, panels):
        for k in MODELS:
            sc = score(df, k)[m]
            f, t, _ = roc_curve(y[m], sc)
            ax.plot(t, f, color=COL[k], ls=LS[k], lw=2.2, label=f"{k} (AUC {roc_auc_score(y[m], sc):.4f})")
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(1e-4, 1.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Signal efficiency (prompt + tau)", fontsize=17)
        ax.set_ylabel(f"Background efficiency ({blab})", fontsize=17)
        ax.legend(loc="lower right", fontsize=11, frameon=False)
        ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=15, fontstyle="italic")
        ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=15)
        ax.text(0.04, 0.96, f"{text}\n{int(y[m].sum())} sig., {int((~y[m]).sum())} bkg.", transform=ax.transAxes, va="top", fontsize=12)
    fig.tight_layout()
    save(fig, stem)


def main():
    df = joined()
    pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
           & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    sig = (df["prompt"] | df["tau"]).values
    tt, pt = (df["sample"] == "tt").values, df["Lepton_pt"].values
    rest = "b, c, conversion, fake"
    roc_grid(df, [(rf"$t\bar{{t}}$, presel., {lo} $\leq p_T$ < {hi} GeV", pre & tt & (pt >= lo) & (pt < hi), sig, rest)
                  for lo, hi in ((10, 20), (20, 50), (50, 100), (100, 1000))], "cmp_old_roc_promptTau_vs_rest_ptbins_TT")
    panels = [(r"$t\bar{t}$ + DY, presel.", pre, sig, rest), (r"$t\bar{t}$, presel.", pre & tt, sig, rest)]
    for c in ("fake", "conversion", "b|c"):
        b = np.zeros(len(df), bool)
        for x in c.split("|"):
            b |= df[x].values
        panels.append((rf"$t\bar{{t}}$, presel., vs {c.replace('|', ' + ')}", pre & tt & (sig | b), sig, c.replace("|", ", ")))
    panels.append((r"DY, presel.", pre & ~tt, sig, rest))
    roc_grid(df, panels, "cmp_old_roc_promptTau_vs_bkg")
    # background at 90 % signal efficiency, paired bootstrap (30) relative to v5aux3
    rows = []
    rng = np.random.default_rng(1)
    for lab, m in (("presel, all", pre), ("presel, TT", pre & tt), ("presel, TT, pT<20", pre & tt & (pt < 20)),
                   ("presel, TT, pT>=20", pre & tt & (pt >= 20)), ("presel, DY", pre & ~tt)):
        y = sig[m]
        S = {k: score(df, k)[m] for k in MODELS}
        boots = [rng.integers(0, len(y), len(y)) for _ in range(30)]
        ref = S["v5aux3"]
        for k, s in S.items():
            rows.append(dict(selection=lab, model=k, n_sig=int(y.sum()), n_bkg=int((~y).sum()), AUC=roc_auc_score(y, s),
                             bkg_at_90=bkg_at(y, s), rel_to_v5aux3=bkg_at(y, s) / bkg_at(y, ref) - 1,
                             err=np.std([bkg_at(y[i], s[i]) / bkg_at(y[i], ref[i]) for i in boots])))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "cmp_old_table.csv"), index=False, float_format="%.5f")
    with pd.option_context("display.width", 200):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    # charge flip and dressed-pT regression: v5aux3 vs the old aux models
    aux = [k for k in OLD if f"{k}:score_chargeflip" in df]
    d = df[df["flip_label"] >= 0]
    y = d["flip_label"].values == 1
    for k in ["v5aux3"] + aux:
        s = d["score_chargeflip" if k == "v5aux3" else f"{k}:score_chargeflip"].values
        bce = -np.mean(np.where(y, np.log(np.clip(s, 1e-7, 1)), np.log(np.clip(1 - s, 1e-7, 1))))
        print(f"flip {k}: AUC {roc_auc_score(y, s):.5f}  BCE {bce:.5f}  mean pred {s.mean():.5f} vs true {y.mean():.5f}")
    d = df[df["reg_weight_dressed"] > 0]
    t = d["reg_target_dressed"].values
    Q = {"v5aux3": d["reg_dressed_q50"].values, **{k: d[f"{k}:reg_q50"].values for k in aux}}
    edges = np.array([5, 8, 11, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 250, 500, 1000])
    i = np.digitize(d["Lepton_pt"].values, edges) - 1
    hep.style.use("CMS")
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 11), sharex=True, gridspec_kw={"hspace": 0})
    for k, q in [("reco", np.zeros_like(t))] + list(Q.items()):
        r = np.exp(q - t)
        med = [np.median(r[i == b]) - 1 if (i == b).sum() >= 50 else np.nan for b in range(len(edges) - 1)]
        wid = [W68(r[i == b]) if (i == b).sum() >= 50 else np.nan for b in range(len(edges) - 1)]
        c, ls = ("k", ":") if k == "reco" else (COL[k], LS[k])
        a0.stairs(100 * np.array(med), edges, color=c, ls=ls, lw=2.2, label=f"{k}: w68 {W68(r):.4f}")
        a1.stairs(100 * np.array(wid), edges, color=c, ls=ls, lw=2.2)
        print(f"reg dressed {k}: median {np.median(r) - 1:+.5f}  w68 {W68(r):.5f}")
    a0.axhline(0, color="gray", lw=1)
    a0.set_ylabel("Median(corr. / gen) - 1 [%]", fontsize=17)
    a0.legend(loc="lower right", fontsize=12, frameon=False)
    a0.text(0.0, 1.01, "Private work (CMS simulation)", transform=a0.transAxes, va="bottom", fontsize=17, fontstyle="italic")
    a0.text(1.0, 1.01, "2024 (13.6 TeV)", transform=a0.transAxes, ha="right", va="bottom", fontsize=17)
    a0.text(0.04, 0.95, "Prompt electrons, dressed gen target", transform=a0.transAxes, va="top", fontsize=14)
    a1.set_ylabel("68% half width [%]", fontsize=17)
    a1.set_ylim(0.0001, None)
    a1.set_xscale("log")
    a1.set_xticks([5, 10, 20, 50, 100, 200, 500, 1000])
    a1.set_xticklabels(["5", "10", "20", "50", "100", "200", "500", "1000"])
    a1.set_xlim(5, 1000)
    a1.set_xlabel("Reconstructed $p_T$ [GeV]", fontsize=18)
    save(fig, "cmp_old_ptreg_dressed_vs_recopt")


if __name__ == "__main__":
    main()
