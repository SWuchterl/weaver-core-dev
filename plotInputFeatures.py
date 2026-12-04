#!/usr/bin/env python3
"""Plot every branch of the electron ParT parquet ntuples, normalized per truth class.

Truth classes are derived from `genPartFlav`, matching the definitions in
data/electron_ParT_unwnone_withRH.yaml (new_variables: prompt/tau/heavy/light/fake).
Also reports NaN/Inf counts and outlier-robust mean/std per branch.
"""

import argparse
import glob
import os

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_INPUT_ELECTRON = (
    "/eos/cms/store/group/phys_top/Run3Vcb/part/fromjules_v2/electron/parTsplitElectron/"
    "TTTT_TuneCP5_13TeV-amcatnlo-pythia8/"
    "NanoTuples-uParTv3-parTlepID-NanoAODv15_RunIISummer20UL18MiniAODv2-106X_v16-v2/"
    "*/electron_*2*1*.parquet"
)
DEFAULT_INPUT_MUON = (
    "/eos/cms/store/cmst3/group/deepjet/leptonid/fromjules_v2/muon/parTsplit/TTTT_TuneCP5_13TeV-amcatnlo-pythia8/NanoTuples-uParTv3-parTlepID-NanoAODv15_RunIISummer20UL18MiniAODv2-106X_v16-v2/"
    "*/muon_*2*1*1*.parquet"
)

# Fixed categorical colors (CVD-safe order), one per truth class.
CLASS_COLORS = {
    "prompt": "#2a78d6",
    "tau":    "#eb6834",
    "heavy":  "#1baf7a",
    "light":  "#eda100",
    "fake":   "#e87ba4",
}
CLASS_ORDER = list(CLASS_COLORS)

N_BINS = 60

# Branches that must never be proposed as classifier inputs.
EXCLUDE_BRANCHES = {"genPartFlav", "event", "run", "luminosityBlock"}
# Per-event multiplicities; these set the collection length, not a per-candidate feature.
COUNT_BRANCHES_ELECTRON = {"pf": "nPF", "lt": "nLT", "sv": "nSV", "rh": "nRH"}
COUNT_BRANCHES_MUON = {"pf": "nPF", "lt": "nLT", "sv": "nSV"}

# COUNT_BRANCH_NAMES = set(COUNT_BRANCHES.values())
# Distinct-value count at/under which a variable is treated as a binary/categorical flag
# rather than standardized like a continuous variable.
FLAG_MAX_UNIQUE = 6
# Values beyond +-CLIP_SIGMA (after mean-shift + sigma-scaling) are proposed to be clipped.
CLIP_SIGMA = 5


def classify(genpartflav):
    """Truth class per event, matching data/electron_ParT_unwnone_withRH.yaml."""
    g = np.abs(genpartflav.to_numpy())
    cls = np.full(len(g), "fake", dtype=object)
    cls[g == 1] = "prompt"
    cls[g == 15] = "tau"
    cls[g == 5] = "heavy"
    cls[(g == 4) | (g == 3)] = "light"
    return cls


def load(files):
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df["truth_class"] = classify(df["genPartFlav"])
    return df


# Rechit-derived `new_variables` from data/electron_ParT_unwnone_withRHv2.yaml
# (energy sort/truncation, cluster-relative time, crystal indices, energy
# fractions, and the lepton-level rechit summaries). Kept as a direct port of
# the yaml block, not a generic expression evaluator: this script has exactly
# one consumer for it. Keep the two in sync by hand.
RECHIT_V2_LENGTH = 100


def add_electron_rechit_v2_variables(df):
    """Compute the rechit-derived features of electron_ParT_unwnone_withRHv2.yaml
    on an already-`load()`-ed DataFrame and add them as new columns, so the
    stats/plotting/preprocessing loop in main() covers them exactly like every
    other branch. Requires nRH, Lepton_energy and the raw RH_* branches."""

    def col(name):
        # ak.Array(df[name].to_list()) is pathologically slow (minutes) at
        # ~1e5+ rows: it infers/promotes types row by row. Build the jagged
        # array from a flat concatenation + per-row counts instead.
        vals = df[name].to_numpy()
        counts = np.fromiter((len(v) for v in vals), dtype=np.int64, count=len(vals))
        flat = np.concatenate(vals) if len(vals) else np.array([])
        return ak.unflatten(flat, counts)

    RH_energy = col("RH_energy")
    RH_dR_lep = col("RH_dR_lep")
    RH_isTimeValid = col("RH_isTimeValid")
    RH_isTimeErrorValid = col("RH_isTimeErrorValid")
    RH_timeError = col("RH_timeError")
    RH_time = col("RH_time")
    RH_isBarrel = col("RH_isBarrel")
    RH_ieta_rel = col("RH_ieta_rel")
    RH_iphi_rel = col("RH_iphi_rel")
    RH_ix_rel = col("RH_ix_rel")
    RH_iy_rel = col("RH_iy_rel")
    RH_energyError = col("RH_energyError")
    RH_recoFlag = col("RH_recoFlag")
    RH_fraction = col("RH_fraction")
    RH_eta_rel = col("RH_eta_rel")
    RH_phi_rel = col("RH_phi_rel")
    RH_chi2 = col("RH_chi2")
    nRH = df["nRH"].to_numpy().astype(float)
    Lepton_energy = df["Lepton_energy"].to_numpy().astype(float)

    RH_esum = ak.sum(RH_energy, axis=1)
    RH_wcore = ak.sum(RH_energy * (RH_dR_lep < 0.04) * (RH_isTimeValid > 0), axis=1)
    RH_tcore = ak.sum(RH_energy * RH_time * (RH_dR_lep < 0.04) * (RH_isTimeValid > 0), axis=1) / \
        ak.where(RH_wcore > 0, RH_wcore, 1.0)
    RH_sigt = ak.where((RH_isTimeErrorValid > 0) & (RH_isTimeValid > 0),
                        np.minimum(np.maximum(RH_timeError, 0.05), 20.0), 0.0)
    RH_isig = ak.sum((RH_dR_lep < 0.04) * (RH_sigt > 0) / np.maximum(RH_sigt, 0.05) ** 2, axis=1)
    RH_sigcore2 = 1.0 / ak.where(RH_isig > 0, RH_isig, 25.0)
    RH_trel = (RH_time - RH_tcore) * (RH_isTimeValid > 0)
    RH_i1 = ak.where(RH_isBarrel > 0, RH_ieta_rel, RH_ix_rel)
    RH_i2 = ak.where(RH_isBarrel > 0, RH_iphi_rel, RH_iy_rel)
    RH_eerr_rel = RH_energyError / np.maximum(RH_energy, 1e-3)
    RH_rfnz = (RH_recoFlag != 0) * 1.0

    RH_ord = ak.argsort(RH_energy, ascending=False)
    RHs_energy = RH_energy[RH_ord]
    RHs_eerr_rel = RH_eerr_rel[RH_ord]
    RHs_trel = RH_trel[RH_ord]
    RHs_sigt = RH_sigt[RH_ord]
    RHs_dR_lep = RH_dR_lep[RH_ord]
    RHs_fraction = RH_fraction[RH_ord]
    RHs_chi2 = RH_chi2[RH_ord]
    RHs_i1 = RH_i1[RH_ord]
    RHs_i2 = RH_i2[RH_ord]
    RHs_eta_rel = RH_eta_rel[RH_ord]
    RHs_phi_rel = RH_phi_rel[RH_ord]
    RHs_rfnz = RH_rfnz[RH_ord]

    RHs_energy_log = np.log(np.maximum(RHs_energy, 1e-3))
    RHs_efrac_log = np.log(np.maximum(RHs_energy / ak.where(RH_esum > 0, RH_esum, 1.0), 1e-6))
    RHs_erel_log = np.log(np.maximum(RHs_energy / Lepton_energy, 1e-6))
    RHs_rank_asinh = np.arcsinh(ak.local_index(RHs_energy, axis=1) / 4.0)
    RHs_dR_log = np.log(np.maximum(RHs_dR_lep, 1e-4))
    RHs_i1_asinh = np.arcsinh(RHs_i1 / 2.0)
    RHs_i2_asinh = np.arcsinh(RHs_i2 / 2.0)
    RHs_trel_asinh = np.arcsinh(RHs_trel / 2.0)
    RHs_tsig = RHs_trel / np.sqrt(RHs_sigt ** 2 + RH_sigcore2 + 1e-4) * (RHs_sigt > 0)
    RHs_sigt_log = np.log(ak.where(RHs_sigt > 0, RHs_sigt, 1.0))

    Lepton_nRH_asinh = np.arcsinh(nRH / 10.0)
    Lepton_RHesum_log = np.log(np.maximum(RH_esum, 1e-3))
    Lepton_RHcoreFrac = RH_wcore / ak.where(RH_esum > 0, RH_esum, 1.0)
    Lepton_RHtrms = np.sqrt(np.maximum(
        ak.sum(RH_energy * RH_trel ** 2 * (RH_dR_lep < 0.04) * (RH_isTimeValid > 0), axis=1) /
        ak.where(RH_wcore > 0, RH_wcore, 1.0), 0.0))
    Lepton_RHeoot = ak.sum(RH_energy * (np.abs(RH_trel) > 3) * (RH_isTimeValid > 0), axis=1) / \
        ak.where(RH_esum > 0, RH_esum, 1.0)
    Lepton_RHscFrac = ak.sum(RH_energy * (RH_fraction > 0.9), axis=1) / ak.where(RH_esum > 0, RH_esum, 1.0)
    # NEW: count of rechits carrying no supercluster membership at all, the
    # other half of the RH_fraction summary recommended alongside RHscFrac
    # (ELECTRON_RECHITS_FINDINGS.md section 5) and not yet in the yaml.
    Lepton_RHzeroFracCount_asinh = np.arcsinh(ak.sum(RH_fraction <= 0, axis=1) / 5.0)

    def put_jagged(name, arr):
        # ak.to_list() + per-row np.asarray() is the same row-by-row trap as
        # col() above; flatten once and split on the count boundaries instead.
        trimmed = arr[:, :RECHIT_V2_LENGTH]
        flat = ak.to_numpy(ak.flatten(trimmed, axis=1)).astype(float)
        counts = ak.to_numpy(ak.num(trimmed, axis=1))
        df[name] = pd.array(np.split(flat, np.cumsum(counts)[:-1]), dtype=object)

    def put_flat(name, arr):
        df[name] = ak.to_numpy(arr).astype(float)

    for name, arr in [
        ("RHs_energy_log", RHs_energy_log), ("RHs_efrac_log", RHs_efrac_log),
        ("RHs_erel_log", RHs_erel_log), ("RHs_eerr_rel", RHs_eerr_rel),
        ("RHs_rank_asinh", RHs_rank_asinh), ("RHs_dR_lep", RHs_dR_lep),
        ("RHs_dR_log", RHs_dR_log), ("RHs_i1_asinh", RHs_i1_asinh),
        ("RHs_i2_asinh", RHs_i2_asinh), ("RHs_trel_asinh", RHs_trel_asinh),
        ("RHs_tsig", RHs_tsig), ("RHs_sigt_log", RHs_sigt_log),
        ("RHs_chi2", RHs_chi2), ("RHs_fraction", RHs_fraction), ("RHs_rfnz", RHs_rfnz),
        ("RHs_eta_rel", RHs_eta_rel), ("RHs_phi_rel", RHs_phi_rel),
    ]:
        put_jagged(name, arr)

    for name, arr in [
        ("Lepton_nRH_asinh", Lepton_nRH_asinh), ("Lepton_RHesum_log", Lepton_RHesum_log),
        ("Lepton_RHcoreFrac", Lepton_RHcoreFrac), ("Lepton_RHtrms", Lepton_RHtrms),
        ("Lepton_RHeoot", Lepton_RHeoot), ("Lepton_RHscFrac", Lepton_RHscFrac),
        ("Lepton_RHzeroFracCount_asinh", Lepton_RHzeroFracCount_asinh),
    ]:
        put_flat(name, arr)

    return df


def branch_values_by_class(df, col):
    """Return {class: flattened float array} and whether `col` is a jagged (list) branch."""
    is_jagged = df[col].dtype == object
    result = {}
    for cls in CLASS_ORDER:
        sub = df.loc[df["truth_class"] == cls, col]
        if is_jagged:
            arrays = [np.asarray(x, dtype=float) for x in sub.to_numpy()]
            arr = np.concatenate(arrays) if arrays else np.array([], dtype=float)
        else:
            arr = sub.to_numpy(dtype=float)
        result[cls] = arr
    return result, is_jagged


def compute_stats(all_values):
    n_total = all_values.size
    n_nan = int(np.isnan(all_values).sum())
    n_inf = int(np.isinf(all_values).sum())
    finite = all_values[np.isfinite(all_values)]
    if finite.size == 0:
        return dict(n_total=n_total, n_nan=n_nan, n_inf=n_inf, mean=np.nan, std=np.nan,
                    robust_mean=np.nan, robust_std=np.nan, p1=np.nan, p99=np.nan)
    p1, p99 = np.percentile(finite, [1, 99])
    clipped = finite[(finite >= p1) & (finite <= p99)]
    return dict(
        n_total=n_total, n_nan=n_nan, n_inf=n_inf,
        mean=finite.mean(), std=finite.std(),
        robust_mean=clipped.mean() if clipped.size else np.nan,
        robust_std=clipped.std() if clipped.size else np.nan,
        p1=p1, p99=p99,
    )


def get_range(p1, p99, values_by_class):
    if np.isfinite(p1) and np.isfinite(p99) and p99 > p1:
        return p1, p99
    finite_vals = [v[np.isfinite(v)] for v in values_by_class.values()]
    finite_vals = [v for v in finite_vals if v.size]
    if not finite_vals:
        return 0.0, 1.0
    all_vals = np.concatenate(finite_vals)
    lo, hi = all_vals.min(), all_vals.max()
    if hi <= lo:
        lo, hi = lo - 0.5, lo + 0.5
    return lo, hi


def is_integer_like(values_by_class):
    finite_vals = [v[np.isfinite(v)] for v in values_by_class.values()]
    finite_vals = [v for v in finite_vals if v.size]
    if not finite_vals:
        return False
    all_vals = np.concatenate(finite_vals)
    return np.allclose(all_vals, np.round(all_vals))


def make_bins(lo, hi, values_by_class):
    if is_integer_like(values_by_class) and (hi - lo) <= 200:
        lo, hi = np.floor(lo), np.ceil(hi)
        return np.arange(lo, hi + 2) - 0.5
    return np.linspace(lo, hi, N_BINS + 1)


def plot_branch(col, values_by_class, stats, outdir):
    lo, hi = get_range(stats["p1"], stats["p99"], values_by_class)
    bins = make_bins(lo, hi, values_by_class)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    for cls in CLASS_ORDER:
        v = values_by_class[cls]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2,
                 color=CLASS_COLORS[cls], label=cls)

    ax.set_xlabel(col, color="#0b0b0b")
    ax.set_ylabel("normalized", color="#0b0b0b")
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")
    ax.tick_params(colors="#52514e")
    ax.legend(frameon=False, fontsize=8)

    nan_frac = stats["n_nan"] / stats["n_total"] if stats["n_total"] else 0.0
    inf_frac = stats["n_inf"] / stats["n_total"] if stats["n_total"] else 0.0
    info = (
        f"mean={stats['mean']:.4g}  std={stats['std']:.4g}\n"
        f"robust mean={stats['robust_mean']:.4g}  robust std={stats['robust_std']:.4g}\n"
        f"NaN: {stats['n_nan']} ({nan_frac:.2%})  Inf: {stats['n_inf']} ({inf_frac:.2%})"
    )
    ax.text(0.02, 0.98, info, transform=ax.transAxes, ha="left", va="top",
            fontsize=7, color="#52514e",
            bbox=dict(boxstyle="round", facecolor="#fcfcfb", edgecolor="#c3c2b7", alpha=0.9))

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{col}.png"), dpi=140)
    plt.close(fig)


def round_sig(x, sig=3):
    """Round to `sig` significant figures."""
    if x is None or not np.isfinite(x) or x == 0:
        return 0.0
    from math import floor, log10
    digits = sig - int(floor(log10(abs(x)))) - 1
    return round(x, digits)


def classify_collection(col, particletype="electron"):
    if particletype == "electron":
        # RHs_/RHv_: the sorted/vector-channel rechit variables of
        # electron_ParT_unwnone_withRHv2.yaml (add_electron_rechit_v2_variables).
        for prefix, name in [("Lepton_", "lepton"), ("PF_", "pf"), ("LT_", "lt"),
                            ("SV_", "sv"), ("RH_", "rh"), ("RHs_", "rh"), ("RHv_", "rh")]:
            if col.startswith(prefix):
                return name
        return "other"
    else:
        for prefix, name in [("Muon_", "lepton"), ("PF_", "pf"), ("LT_", "lt"),
                            ("SV_", "sv")]:
            if col.startswith(prefix):
                return name
        return "other"


def propose_preprocessing(col, all_values, stats, rng, particletype="electron"):
    """Usability check + proposed [subtract_by, multiply_by, clip_min, clip_max]
    for `col`, in the same style as data/electron_ParT_unwnone_withRH.yaml."""
    collection = classify_collection(col, particletype=particletype)
    n_total = stats["n_total"]
    nan_frac = stats["n_nan"] / n_total if n_total else 1.0
    finite = all_values[np.isfinite(all_values)]

    if particletype == "electron":
        COUNT_BRANCHES = COUNT_BRANCHES_ELECTRON
    else:
        COUNT_BRANCHES = COUNT_BRANCHES_MUON

    COUNT_BRANCH_NAMES = set(COUNT_BRANCHES.values())

    usable, reason, n_unique = True, "", None
    if col in EXCLUDE_BRANCHES:
        usable, reason = False, "bookkeeping/truth branch, exclude from inputs"
    elif col in COUNT_BRANCH_NAMES:
        usable, reason = False, "multiplicity count; used to set collection length, not a per-candidate feature"
    elif col.endswith("_mask"):
        usable, reason = False, "padding mask; trivial (all 1) in this unpadded ntuple"
    elif finite.size == 0:
        usable, reason = False, "no finite values"
    else:
        sample = finite if finite.size <= 200_000 else rng.choice(finite, size=200_000, replace=False)
        n_unique = int(np.unique(sample).size)
        if n_unique <= 1:
            usable, reason = False, "constant / zero variance"
        elif nan_frac > 0.5:
            usable, reason = False, f"too many NaNs ({nan_frac:.1%})"

    kind = ""
    subtract_by = multiply_by = clip_min = clip_max = None
    if usable:
        if n_unique <= FLAG_MAX_UNIQUE:
            kind = "flag"
            subtract_by, multiply_by = 0.0, 1.0
            reason = f"binary/categorical flag ({n_unique} distinct values), use as-is"
        else:
            kind = "continuous"
            robust_std = stats["robust_std"]
            scale = 1.0 / robust_std if robust_std and robust_std > 1e-9 else 1.0
            subtract_by = round_sig(stats["robust_mean"])
            multiply_by = round_sig(scale)
            clip_min, clip_max = -CLIP_SIGMA, CLIP_SIGMA
            reason = "standardized to outlier-robust mean/std, clipped at +-{}".format(CLIP_SIGMA)

    if not usable:
        yaml_line = f"# - [{col}, ...]  # excluded: {reason}"
    elif kind == "flag":
        yaml_line = f"- [{col}, null]"
    else:
        yaml_line = f"- [{col}, {subtract_by}, {multiply_by}, {clip_min}, {clip_max}]"

    return dict(branch=col, collection=collection, usable=usable, kind=kind, reason=reason,
                n_unique=n_unique, nan_frac=nan_frac, subtract_by=subtract_by,
                multiply_by=multiply_by, clip_min=clip_min, clip_max=clip_max, yaml_line=yaml_line)


def propose_lengths(df, particletype="electron"):

    if particletype == "electron":
        COUNT_BRANCHES = COUNT_BRANCHES_ELECTRON
    else:
        COUNT_BRANCHES = COUNT_BRANCHES_MUON

    COUNT_BRANCH_NAMES = set(COUNT_BRANCHES.values())

    """Proposed padded `length` per collection, from the multiplicity distributions."""
    rows = [dict(collection="lepton", count_branch=None, p50=1, p90=1, p95=1, p99=1, max=1,
                 recommended_length=1, note="one lepton per event (not jagged)")]
    for collection, count_col in COUNT_BRANCHES.items():
        vals = df[count_col].to_numpy(dtype=float)
        p50, p90, p95, p99 = np.percentile(vals, [50, 90, 95, 99])
        recommended = int(np.ceil(p99))
        trunc_frac = float((vals > recommended).mean())
        rows.append(dict(
            collection=collection, count_branch=count_col,
            p50=p50, p90=p90, p95=p95, p99=p99, max=vals.max(),
            recommended_length=recommended,
            note=f"length={recommended} (99th pctile) truncates {trunc_frac:.2%} of events",
        ))
    return pd.DataFrame(rows)


CANDIDATE_LENGTHS = [5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 250, 300]


def truncation_table(df, particletype="electron"):
    if particletype == "electron":
        COUNT_BRANCHES = COUNT_BRANCHES_ELECTRON
    else:
        COUNT_BRANCHES = COUNT_BRANCHES_MUON

    COUNT_BRANCH_NAMES = set(COUNT_BRANCHES.values())

    """Fraction of events truncated at each candidate padded length, per collection."""
    rows = []
    for collection, count_col in COUNT_BRANCHES.items():
        vals = df[count_col].to_numpy(dtype=float)
        for length in CANDIDATE_LENGTHS:
            trunc_frac = float((vals > length).mean())
            rows.append(dict(collection=collection, length=length, truncation_frac=trunc_frac))
            if trunc_frac == 0.0:
                break
    return pd.DataFrame(rows)


def write_proposed_yaml(prep_df, path):
    with open(path, "w") as f:
        f.write("# Proposed preprocessing, auto-generated by plotInputFeatures.py\n")
        f.write("# [var_name, subtract_by, multiply_by, clip_min, clip_max]\n")
        for collection in ["lepton", "pf", "lt", "sv", "rh", "other"]:
            sub = prep_df[prep_df["collection"] == collection]
            if sub.empty:
                continue
            f.write(f"\n# ---- {collection} ----\n")
            for line in sub["yaml_line"]:
                f.write(f"{line}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT_ELECTRON,
                         help="glob pattern for input parquet files; comma-separate several patterns")
    parser.add_argument("--outdir", default="plots", help="output directory for plots and stats")
    parser.add_argument("--type", default="electron", help="type of particles to analyze")
    parser.add_argument("--rechit-v2", action="store_true",
                         help="also compute the rechit-derived new_variables of "
                              "electron_ParT_unwnone_withRHv2.yaml (RHs_*, Lepton_RH*) "
                              "so they get plotted and get a proposed preprocessing line")
    args = parser.parse_args()

    if args.input == DEFAULT_INPUT_ELECTRON:
        if args.type == "electron":
            args.input = DEFAULT_INPUT_ELECTRON
        elif args.type == "muon":
            args.input = DEFAULT_INPUT_MUON

    files = sorted({f for pattern in args.input.split(",") for f in glob.glob(pattern.strip())})
    if not files:
        raise SystemExit(f"No files matched: {args.input}")
    print(f"Loading {len(files)} files...")
    df = load(files)
    if args.rechit_v2:
        df = add_electron_rechit_v2_variables(df)
    print(f"Loaded {len(df)} events, {df['truth_class'].value_counts().to_dict()}")

    os.makedirs(args.outdir, exist_ok=True)

    branches = [c for c in df.columns if c != "truth_class"]
    rng = np.random.default_rng(0)
    stats_rows = []
    prep_rows = []
    for i, col in enumerate(branches):
        values_by_class, is_jagged = branch_values_by_class(df, col)
        chunks = [v for v in values_by_class.values() if v.size]
        all_values = np.concatenate(chunks) if chunks else np.array([])
        stats = compute_stats(all_values)
        stats_rows.append({"branch": col, "kind": "jagged" if is_jagged else "scalar", **stats})
        prep_rows.append(propose_preprocessing(col, all_values, stats, rng, particletype=args.type))

        if stats["n_nan"] > 0 or stats["n_inf"] > 0:
            print(f"WARNING: {col}: {stats['n_nan']} NaN, {stats['n_inf']} Inf "
                  f"out of {stats['n_total']} values")

        plot_branch(col, values_by_class, stats, args.outdir)
        if (i + 1) % 20 == 0:
            print(f"  plotted {i + 1}/{len(branches)} branches")

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(os.path.join(args.outdir, "feature_stats.csv"), index=False)
    print(f"Wrote {len(branches)} plots and feature_stats.csv to {args.outdir}/")

    # ---- Part 2: usability + preprocessing + collection-length proposals ----
    prep_df = pd.DataFrame(prep_rows)
    prep_df.to_csv(os.path.join(args.outdir, "feature_preprocessing.csv"), index=False)
    write_proposed_yaml(prep_df, os.path.join(args.outdir, "proposed_preprocessing.yaml"))

    n_usable = int(prep_df["usable"].sum())
    print(f"Usable as classifier inputs: {n_usable}/{len(prep_df)} branches "
          f"(see feature_preprocessing.csv, proposed_preprocessing.yaml)")
    for _, row in prep_df[~prep_df["usable"]].iterrows():
        print(f"  excluded {row['branch']}: {row['reason']}")

    length_df = propose_lengths(df, particletype=args.type)
    length_df.to_csv(os.path.join(args.outdir, "collection_lengths.csv"), index=False)
    print("Proposed collection lengths:")
    for _, row in length_df.iterrows():
        print(f"  {row['collection']}: {row['note']}")

    trunc_df = truncation_table(df, particletype=args.type)
    trunc_df.to_csv(os.path.join(args.outdir, "collection_length_truncation.csv"), index=False)
    print("Truncation fraction by candidate length (see collection_length_truncation.csv):")

    if args.type == "electron":
        COUNT_BRANCHES = COUNT_BRANCHES_ELECTRON
    else:
        COUNT_BRANCHES = COUNT_BRANCHES_MUON

    COUNT_BRANCH_NAMES = set(COUNT_BRANCHES.values())

    for collection in COUNT_BRANCHES:
        sub = trunc_df[trunc_df["collection"] == collection]
        print(f"  {collection}: " + ", ".join(
            f"{int(r.length)}->{r.truncation_frac:.2%}" for r in sub.itertuples()))


if __name__ == "__main__":
    main()
