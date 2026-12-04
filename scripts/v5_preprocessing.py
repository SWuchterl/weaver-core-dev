#!/usr/bin/env python3
"""Write explicit weaver preprocessing ([name, subtract, multiply, clip_min, clip_max]) into a v5 data yaml.

Rules, per feature (vector and mask groups are untouched):
  - no transformation ([name, null]): names also used as vector channels (weaver
    needs the same form in every group), eta/phi offsets, flags and small integers
    (all integer, <= 30 values), and variables already inside [-1, 1];
    every v5 input group starts with BatchNorm, which scales them.
  - zero-inflated (one value has > 50% of the entries, e.g. 0 when a has* flag
    is 0): subtract that value, multiply = 1 / robust width of the other entries.
  - otherwise: a sentinel (one value with > 1% of entries, > 8 robust widths
    from the rest, e.g. -999 or log(1e-8)) is excluded from the statistics; it
    lands on the clip bound. subtract = median, multiply = 1 / robust width
    ((p84 - p16) / 2, or the std of the p1-p99 core if that is 0).
  - clip at +-5; at +-10 if more than 0.5% of the non-sentinel entries pass +-5.

Usage: python3 scripts/v5_preprocessing.py data/electron_ParT_v5.yaml '<file glob or .txt list>' [max_files]
(.root trees or .parquet files)
Rewrites the yaml in place (method: manual). Run it again on the training files
after every ntuple change.
"""
import glob
import re
import sys

import awkward as ak
import numpy as np
import uproot
import yaml


def stats(x):
    vals, cnt = np.unique(x, return_counts=True)
    top = cnt.argmax()
    if cnt[top] > 0.5 * len(x) and len(x) - cnt[top] >= 100:
        # zero-inflated (e.g. 0 when the has* flag is 0): keep that value at 0, scale by the other entries
        rest = x[x != vals[top]]
        q16, q84 = np.percentile(rest, [16, 84])
        w = (q84 - q16) / 2 if q84 > q16 else max(rest.std(), 1e-12)
        z = (x - vals[top]) / w
        clip = 10 if np.mean(np.abs(z) > 5) > 0.005 else 5
        return float(vals[top]), float(1 / w), clip, None, float(np.mean(np.abs(z) > clip))
    sentinels = []
    for i in np.argsort(-cnt)[:3]:
        if cnt[i] / len(x) <= 0.01:
            break
        rest = x[x != vals[i]]
        if len(rest) < 100:
            continue
        q16, q50, q84 = np.percentile(rest, [16, 50, 84])
        if abs(vals[i] - q50) > 8 * max((q84 - q16) / 2, 1e-12):
            sentinels.append(float(vals[i]))
            x = rest
    sentinel = sentinels[0] if sentinels else None
    q1, q16, q50, q84, q99 = np.percentile(x, [1, 16, 50, 84, 99])
    w = (q84 - q16) / 2
    if w <= 0:
        core = x[(x >= q1) & (x <= q99)]
        w = core.std() if core.std() > 0 else 1.0
    z = (x - q50) / w
    clip = 10 if np.mean(np.abs(z) > 5) > 0.005 else 5
    return float(q50), float(1 / w), clip, sentinel, float(np.mean(np.abs(z) > clip))


def main(path, pattern, max_files=50):
    cfg = yaml.safe_load(open(path))
    feats = [(g, v if isinstance(v, str) else v[0]) for g, o in cfg["inputs"].items() if g.endswith("_features") for v in o["vars"]]
    names = sorted({n for _, n in feats})
    in_vectors = {v if isinstance(v, str) else v[0] for g, o in cfg["inputs"].items() if not g.endswith("_features") for v in o["vars"]}
    if pattern.endswith(".txt"):  # file list, one path per line, used as given
        files = [l.strip() for l in open(pattern) if l.strip()]
    elif pattern.startswith("root://"):
        from weaver.utils.data.fileio import _glob_files
        files = sorted(_glob_files(pattern))
    else:
        files = sorted(glob.glob(pattern))
    files = files[:: max(1, len(files) // max_files)][:max_files]  # spread over all samples
    sel = cfg["selection"]
    arrs = []
    for f in files:
        cols = names + ["Lepton_pt", "Lepton_eta", "Lepton_genCategory", "event"]
        if f.endswith(".parquet"):
            from weaver.utils.data.fileio import _read_parquet
            a = _read_parquet(f, cols)
        else:
            a = uproot.open(f)[cfg["treename"]].arrays(cols)
        m = eval(sel, {"np": np, **{k: a[k] for k in ("Lepton_pt", "Lepton_eta", "Lepton_genCategory", "event")}})
        arrs.append(a[m])
    a = ak.concatenate(arrs)
    text = open(path).read()
    for g, n in feats:
        x = a[n]
        x = ak.to_numpy(ak.flatten(x) if x.ndim > 1 else x).astype(np.float64)
        integer = np.all(x == np.round(x)) and len(np.unique(x)) <= 30
        bounded = x.min() >= -1 and x.max() <= 1
        if n in in_vectors or n.endswith(("_eta_rel", "_phi_rel", "_eta_reltrk", "_phi_reltrk")) or integer or bounded:
            new, note = f"[{n}, null]", ""
        else:
            c, s, clip, sent, lost = stats(x)
            new = f"[{n}, {c:.4g}, {s:.4g}, {-clip}, {clip}]"
            note = (f"  # sentinel {sent:.4g} -> {-clip if sent < c else clip}" if sent is not None else "") + (
                f"  # {100 * lost:.1f}% beyond +-{clip}" if lost > 0.001 else "")
        pat = re.compile(rf"^(\s+- )(\[{re.escape(n)}, null\]|{re.escape(n)}|\[{re.escape(n)},[^\]]*\])[^\n]*$", re.M)
        text, k = pat.subn(lambda m_: m_.group(1) + new + note, text, count=1)
        assert k == 1, n
    text = text.replace("   method: auto\n", "   method: manual\n")
    open(path, "w").write(text)
    print(f"{len(feats)} features from {len(files)} files, {len(a)} electrons")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
