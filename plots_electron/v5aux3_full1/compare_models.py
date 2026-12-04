"""New full run against the older electron models, all tested on the same ParTSamples2024 Parquet test events
(test groups dy1-3, tt1-3 of run_electron_v5.sh; old models: scripts/run_old_electron_on_parts2024pq.sh). Run from the repo root:
    PRED=predict/<new run>[/epochN] OUTDIR=plots_electron/v5aux3_full1/compare python plots_electron/v5aux3_full1/compare_models.py
"""
import glob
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

from make_plots import CLASSES, KEY, OUT, PLOTCACHE, load, ratio_panel, save  # noqa: E402

NEW = os.environ.get("NEWNAME", "v5aux3 full (4 GPU, 2.3 G)")
B = "predict/electron_ParT_{}.ddp2-bs1024-lr2p50e-04.nepoch20.{}.on_parts2024pq"
T = "trainingTest_v1"
SETS = {
    "previous": {"v5aux3 (2 GPU, 276 M)": B.format("v5aux3", "parts2024.test1")},  # run A dropped (user, 2026-10-27)
    "architectures": {"v5": B.format("v5", T + ".test1"), "v2base": B.format("v2base", T + ".test1"), "S": B.format("S", T + ".test1"),
                      "v6 (option C)": B.format("v6", T + ".test1"), "R0 (no calo encoders)": B.format("v5", T + ".r0.test1"),
                      "ECAL encoder only": B.format("v5", T + ".ecal.test1"), "v5 no ES": B.format("v5", T + ".noes.test1")},
    "data_inputs": {"v5": B.format("v5", T + ".test1"), "v5 half data": B.format("v5", T + ".half"), "v5 long inputs": B.format("v5", T + ".long"),
                    "v2base": B.format("v2base", T + ".test1"), "v2base half data": B.format("v2base", T + ".half"),
                    "v2base no LT": B.format("v2base", T + ".noLT")},
    "seeds": {"v5": B.format("v5", T + ".test1"), "v5 seed B": B.format("v5", T + ".seedB"), "v2base": B.format("v2base", T + ".test1"),
              "v2base seed B": B.format("v2base", T + ".seedB")},
    "aux_heads": {"v5aux": B.format("v5aux", T + ".test1"), "v5aux DSCB": B.format("v5auxdscb", T + ".test1"),
                  "v5aux MDMM": B.format("v5auxmdmm", T + ".test1"), "v5aux3 (2 GPU, 276 M)": B.format("v5aux3", "parts2024.test1")},
}
_TT1 = "trainingTest_v1 (2024 trees: TT 350 + DYto2E 20 + QCD EM 30-50 20 files), 2 GPUs x BS 1024, LR 2.5e-4, 20 epochs x 13.8 M"
DESC = {
    "v5aux3 (2 GPU, 276 M)": "v5aux3, ParTSamples2024 ROOT (TT task 261021_181650 + DYto2E), 2 GPUs x BS 1024, LR 2.5e-4, 20 x 13.8 M",
    "v5": f"v5, {_TT1}", "v5 seed B": f"v5 (other seed), {_TT1}", "v5 half data": f"v5, half of the training events, {_TT1}",
    "v5 long inputs": f"v5 with collection caps x 1.5, {_TT1}", "v2base": f"v2base (v2-small ParT baseline: embed 192/256/192, 8 heads, 8 layers; NPF as 2nd PF token group), {_TT1}",
    "v2base seed B": f"v2base (other seed), {_TT1}", "v2base half data": f"v2base, half of the training events, {_TT1}",
    "v2base no LT": f"v2base without lost tracks, {_TT1}", "S": f"S (all collections incl. all calorimeter hits as main-stage tokens, no sub-encoders), {_TT1}", "v6 (option C)": f"v6, one joint calo encoder, {_TT1}",
    "R0 (no calo encoders)": f"v5 without ECAL / HCAL / ES encoders (cluster scalars as tokens), {_TT1}",
    "ECAL encoder only": f"v5 with ECAL encoder only (no HCAL, no ES), {_TT1}", "v5 no ES": f"v5 without the ES encoder, {_TT1}",
    "v5aux": f"v5 + flip + 1 pT target (dressed), {_TT1}", "v5aux DSCB": f"v5aux with a double-sided Crystal Ball pT head, {_TT1}",
    "v5aux MDMM": f"v5aux with an adaptive flip-loss weight (MDMM-like constraint on the flip BCE), {_TT1}",
}
# loss ladder (same trunk, data and settings; only the loss weights differ). Paths: env LADDER_<X> = predict/<prefix>/epoch<N>;
# a model is used only when its prediction files exist. Heads with loss weight 0 are untrained: never shown (HEADS).
_LP = "predict/electron_ParT_{}.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.{}/epoch39"
_LAD = {"ID + flip (no regression)": os.environ.get("LADDER_IDFLIP", _LP.format("v5aux3noreg", "idflip")),
        "ID only": os.environ.get("LADDER_IDONLY", _LP.format("v5aux3idonly", "full1")),
        "binary": os.environ.get("LADDER_BINARY", _LP.format("v5aux3binary", "binary"))}
SETS["loss_ladder"] = {k: v for k, v in _LAD.items() if v and glob.glob(f"{v}/pred_dy[0-9].root")}
HEADS = {"ID + flip (no regression)": {"flip"}, "ID only": set(), "binary": set()}  # trained aux heads; default: all
DESC.update({"ID + flip (no regression)": "v5aux3noreg (= v5aux3 with W_REG = 0), same settings and data as full1, run on pod b (idflip)",
             "ID only": "v5aux3idonly (= v5aux3 with W_FLIP = 0 and W_REG = 0), same settings and data as full1",
             "binary": "v5aux3binary (= v5aux3 with 2 classes, prompt + tau against b, c, conversion, fake; W_FLIP = W_REG = 0), same settings and data"})
# input/architecture ablations of full1 (same data, settings and losses; last epoch 39 as for the loss ladder)
_ABL = {"no ECAL crystal encoder (norh)": os.environ.get("ABL_NORH", _LP.format("v5aux3norh", "norh")),
        "no HCAL encoder (nohcal)": os.environ.get("ABL_NOHCAL", _LP.format("v5aux3nohcal", "nohcal"))}
SETS["ablation"] = {k: v for k, v in _ABL.items() if v and glob.glob(f"{v}/pred_dy[0-9].root")}
DESC["no ECAL crystal encoder (norh)"] = ("v5aux3norh (= v5aux3 with use_ecal_encoder=False: no RH / RHO crystals, no halo token; "
                                          "CL as direct tokens, HCAL and ES unchanged), same settings and data as full1")
DESC["no HCAL encoder (nohcal)"] = ("v5aux3nohcal (= v5aux3 with use_hcal=False: no HH hits, no per-CL HCAL vector, no HCAL token; "
                                    "ECAL crystal encoder, CL and ES unchanged), same settings and data as full1")
# two checkpoints of the same run: NEW = PRED (e.g. epoch 39), the other from env CMP_EPOCH (= predict/<prefix>/epoch<N>)
_CE = os.environ.get("CMP_EPOCH", "predict/electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1/epoch25")
SETS["epochs"] = {f"same run, {os.path.basename(_CE)}": _CE} if glob.glob(f"{_CE}/pred_dy[0-9].root") else {}
DESC[f"same run, {os.path.basename(_CE)}"] = "the same training, another checkpoint (best validation accuracy and loss)"
CMPSET = os.environ.get("CMPSET", "previous")
OLD = SETS[CMPSET]
MODELS = [NEW] + list(OLD) + ["promptMVA"]
_C = ["#e42536", "#f89c20", "#964a8b", "#9c9ca1", "#7a21dd", "#a96b59", "#000000", "#92dadd"]
_L = ["--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)), "--", "-.", ":"]
COL = {NEW: "#5790fc", "promptMVA": "#717581", **{k: _C[i % 8] for i, k in enumerate(OLD)}}
LS = {NEW: "-", "promptMVA": (0, (1, 1)), **{k: _L[i % 8] for i, k in enumerate(OLD)}}
W68 = lambda v: 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))  # noqa: E731
J = ["grp"] + KEY


def joined():
    cache = (os.path.join(PLOTCACHE, os.path.abspath(OUT).strip("/").replace("/", "_") + f"_compare_{CMPSET}.parquet")
             if PLOTCACHE else os.path.join(OUT, f"compare_{CMPSET}.parquet"))
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = load()
    df["grp"] = (df["file"] // 10**7).astype(int).astype(str) + df["sample"]
    for name, d in OLD.items():
        parts = []
        for s in ("dy", "tt"):
            for k, f in enumerate(sorted(glob.glob(f"{d}/pred_{s}[0-9].root"))):
                t = uproot.open(f)["Events"]
                cols = KEY + [c for c in t.keys() if c in ["score_" + x for x in CLASSES] + ["score_prompt_tau"] or c == "score_chargeflip"
                              or c.startswith("reg_") and "_q" in c]
                p = t.arrays(cols, library="pd")
                p["event_no"] = p["event_no"].astype(np.int64)
                p["grp"] = str(k) + s
                parts.append(p)
        p = pd.concat(parts, ignore_index=True)
        p = p.rename(columns={c: f"{name}:{c}" for c in p.columns if c not in J})
        n = len(df)
        df = df.merge(p, on=J, how="inner", validate="1:1")
        print(f"{name}: {len(p)} electrons, {len(df)} of {n} joined")
        assert len(df) >= 0.999 * n
    df.to_parquet(cache)
    return df


def score(df, m, c="prompt+tau"):
    if m == "promptMVA":
        return df["Lepton_ID_promptMVA"].values
    pre = "" if m == NEW else f"{m}:"
    if f"{pre}score_prompt_tau" in df:  # binary model (prompt + tau against non-prompt)
        return df[f"{pre}score_prompt_tau"].values
    return (df[f"{pre}score_prompt"] + df[f"{pre}score_tau"]).values


def bkg_at(y, s, eff=0.9):
    f, t, _ = roc_curve(y, s)
    return np.interp(eff, t, f)


def roc_grid(df, panels, stem):
    hep.style.use("CMS")
    nc = (len(panels) + 1) // 2
    fig, axs = plt.subplots(2, nc, figsize=(8 * nc, 15))
    for ax, (text, m, y, blab) in zip(axs.flat, panels):
        grid, cur = np.linspace(0.3, 1, 300), {}
        for k in MODELS:
            sc = score(df, k)[m]
            f, t, _ = roc_curve(y[m], sc)
            cur[k] = np.interp(grid, t, f)
            ax.plot(t, f, color=COL[k], ls=LS[k], lw=2.2, label=f"{k} (AUC {roc_auc_score(y[m], sc):.4f})")
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(1e-4, 1.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Signal efficiency (prompt + tau)", fontsize=17)
        ax.set_ylabel(f"Bkg. efficiency ({blab})", fontsize=15)
        ax.legend(loc="lower right", fontsize=11, frameon=False)
        ax.text(0.0, 1.01, "Private work (CMS simulation)", transform=ax.transAxes, va="bottom", fontsize=15, fontstyle="italic")
        ax.text(1.0, 1.01, "2024 (13.6 TeV)", transform=ax.transAxes, ha="right", va="bottom", fontsize=15)
        ax.text(0.04, 0.96, f"{text}\n{int(y[m].sum())} sig., {int((~y[m]).sum())} bkg.", transform=ax.transAxes, va="top", fontsize=12)
        ratio_panel(ax, grid, cur, NEW, COL.get, LS.get, "Ratio to\nnew run", "Signal efficiency (prompt + tau)",
                    floor=1.0 / max(int((~y[m]).sum()), 1))
    fig.tight_layout()
    save(fig, stem)


def main():
    import make_plots
    df = joined()
    make_plots.FOOTER[0] = "\n".join(
        [f"Comparison set '{CMPSET}', all models on the same test electrons. {NEW}: {os.environ.get('MODELDESC', os.environ.get('PRED', ''))}."]
        + [f"{k}: {DESC.get(k, '')}; own inputs and scaling." for k in OLD]
        + ["Test: ParTSamples2024 electron Parquet, test slice event % 10 >= 9, " + os.environ.get("TESTDESC", "batches *0")
           + "; TT = TTto2L2Nu + TTtoLNu2Q + TTto4Q, DY = DYto2E (3 samples). Base selection: 5 < pT < 1000 GeV, |eta| < 2.5, classes 1-10.",
           "presel. = pT > 10 GeV, |eta| < 2.4, miniPFRelIso_all < 0.4, |sip3d_sig| < 8, |dxy| < 0.05 cm, |dz| < 0.1 cm. Signal = prompt + tau, "
           "background = b, c, conversion, fake; score = P(prompt) + P(tau). Regression: prompt, dressed target, corrected = reco x exp(q50)."])
    pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
           & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
    sig = (df["prompt"] | df["tau"]).values
    tt, pt = (df["sample"] == "tt").values, df["Lepton_pt"].values
    rest = "b, c, conversion, fake"
    roc_grid(df, [(rf"$t\bar{{t}}$, presel., {lo} $\leq p_T$ < {hi} GeV", pre & tt & (pt >= lo) & (pt < hi), sig, rest)
                  for lo, hi in ((10, 20), (20, 50), (50, 100), (100, 1000))], "cmp_models_roc_promptTau_vs_rest_ptbins_TT")
    panels = [(r"$t\bar{t}$ + DY, presel.", pre, sig, rest), (r"$t\bar{t}$, presel.", pre & tt, sig, rest)]
    for c in ("fake", "conversion", "b|c"):
        b = np.zeros(len(df), bool)
        for x in c.split("|"):
            b |= df[x].values
        panels.append((rf"$t\bar{{t}}$, presel., vs {c.replace('|', ' + ')}", pre & tt & (sig | b), sig, c.replace("|", ", ")))
    panels.append((r"DY, presel.", pre & ~tt, sig, rest))
    roc_grid(df, panels, "cmp_models_roc_promptTau_vs_bkg")
    # background at 90 % signal efficiency, paired bootstrap (30) relative to the new run
    rows = []
    rng = np.random.default_rng(1)
    for lab, m in (("presel, all", pre), ("presel, TT", pre & tt), ("presel, TT, pT<20", pre & tt & (pt < 20)),
                   ("presel, TT, pT>=20", pre & tt & (pt >= 20)), ("presel, DY", pre & ~tt)):
        y = sig[m]
        S = {k: score(df, k)[m] for k in MODELS}
        boots = [rng.integers(0, len(y), len(y)) for _ in range(30)]
        ref = S[NEW]
        for k, s in S.items():
            rows.append(dict(selection=lab, model=k, n_sig=int(y.sum()), n_bkg=int((~y).sum()), AUC=roc_auc_score(y, s),
                             bkg_at_90=bkg_at(y, s), rel_to_new=bkg_at(y, s) / bkg_at(y, ref) - 1,
                             err=np.std([bkg_at(y[i], s[i]) / bkg_at(y[i], ref[i]) for i in boots])))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "cmp_models_table.csv"), index=False, float_format="%.5f")
    with pd.option_context("display.width", 200):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    # charge flip and dressed-pT regression: v5aux3 vs the old aux models
    aux = [k for k in OLD if f"{k}:score_chargeflip" in df and "flip" in HEADS.get(k, {"flip"})]
    d = df[df["flip_label"] >= 0]
    y = d["flip_label"].values == 1
    for k in [NEW] + aux:
        s = d["score_chargeflip" if k == NEW else f"{k}:score_chargeflip"].values
        bce = -np.mean(np.where(y, np.log(np.clip(s, 1e-7, 1)), np.log(np.clip(1 - s, 1e-7, 1))))
        print(f"flip {k}: AUC {roc_auc_score(y, s):.5f}  BCE {bce:.5f}  mean pred {s.mean():.5f} vs true {y.mean():.5f}")
    d = df[df["reg_weight_dressed"] > 0]
    t = d["reg_target_dressed"].values
    q50 = {k: f"{k}:reg_dressed_q50" if f"{k}:reg_dressed_q50" in d else f"{k}:reg_q50" for k in OLD if "reg" in HEADS.get(k, {"reg"})}
    Q = {NEW: d["reg_dressed_q50"].values, **{k: d[c].values for k, c in q50.items() if c in d}}  # models without a q50 head: skipped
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
    save(fig, "cmp_models_ptreg_dressed_vs_recopt")


if __name__ == "__main__":
    main()
