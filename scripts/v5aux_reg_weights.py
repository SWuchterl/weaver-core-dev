"""Regression loss weights for data/electron_ParT_v5aux.yaml (label `reg_weight`).

Prompt electrons (genCategory 1,2) with a dressed gen lepton, train split (event % 10 < 9), all files:
weight flat in log(dressed gen pT), 20 bins 5-1000 GeV, cap 10, mean 1. Prints the edges and weights to paste.
Options (defaults = the v5aux table): --tree, --gen (gen pT branch), --eta, --files (globs, also root://, or .txt lists; .root or .parquet), --every k
(every k-th file of each glob).
"""
import argparse
import glob
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import uproot

D = "/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1"
ap = argparse.ArgumentParser()
ap.add_argument("--tree", default="ntuplizer_electron/Events")
ap.add_argument("--gen", default="Lepton_genDressedPt")
ap.add_argument("--eta", type=float, default=2.5)
ap.add_argument("--files", nargs="+", default=[f"{D}/{s}*/*/*/0000/tree_*.root" for s in ("DYto2E", "QCD", "TTtoLNu2Q")])
ap.add_argument("--every", type=int, default=1)
args = ap.parse_args()
if any(p.startswith("root://") for p in args.files):
    from weaver.utils.data.fileio import _glob_files as globf
else:
    globf = glob.glob
FILES = [f for p in args.files for f in ([l.strip() for l in open(p) if l.strip()] if p.endswith(".txt") else sorted(globf(p)))[::args.every]]
BR = ["Lepton_genCategory", args.gen, "Lepton_pt", "Lepton_eta", "event"]


def read(f):
    if f.endswith(".parquet"):
        from weaver.utils.data.fileio import _read_parquet
        a = _read_parquet(f, BR)
        t = {b: np.asarray(a[b]) for b in BR}
    else:
        t = uproot.open({f: args.tree}).arrays(BR, library="np")
    k, g = t["Lepton_genCategory"], t[args.gen]
    sel = (t["Lepton_pt"] > 5) & (t["Lepton_pt"] < 1000) & (np.abs(t["Lepton_eta"]) < args.eta) & (k >= 1) & (k <= 2) & (t["event"] % 10 < 9)
    return g[sel & (g > 0)]


print("files", len(FILES), args.tree, args.gen)
with ThreadPoolExecutor(16) as ex:
    g = np.concatenate(list(ex.map(read, FILES)))
edges = np.geomspace(5, 1000, 21)
idx = np.clip(np.digitize(g, edges) - 1, 0, len(edges) - 2)
n = np.bincount(idx, minlength=len(edges) - 1).astype(float)
w = n.sum() / len(n) / n
for _ in range(20):
    w = np.minimum(w, 10)
    w /= w[idx].mean()
w = np.minimum(w, 10)
w /= w[idx].mean()
print("electrons", len(g), "effective", round(w[idx].sum() ** 2 / (w[idx] ** 2).sum()))
print("weights", "[" + ", ".join("%.4g" % x for x in w) + "]")
print("edges  ", "[" + ", ".join("%.4g" % x for x in edges) + "]")
