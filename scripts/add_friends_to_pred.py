"""Copy of a prediction folder with the friend columns of the frozen test lists added (key event_no, luminosityBlock,
Lepton_pt). Originals are not changed.  python scripts/add_friends_to_pred.py <pred dir> <friend dir> <out dir>"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import uproot

PD, FD, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
for f in sorted(glob.glob(os.path.join(PD, "pred_*.root"))):
    g = os.path.basename(f)[5:-5]
    t = uproot.open(f)["Events"]
    a = t.arrays(library="np")
    q = pd.DataFrame({"event_no": a["event_no"].astype(np.int64), "luminosityBlock": a["luminosityBlock"].astype(np.int64),
                      "Lepton_pt": a["Lepton_pt"]})
    fd = pd.read_parquet(os.path.join(FD, f"{g}.parquet"))
    new = [c for c in fd.columns if c not in a]
    m = q.merge(fd[["event_no", "luminosityBlock", "Lepton_pt"] + new], on=["event_no", "luminosityBlock", "Lepton_pt"], how="left",
                validate="m:1")
    assert len(m) == len(q) and m[new].notna().all().all(), f"{g}: {m[new].isna().sum().to_dict()} electrons without friend values"
    for c in new:
        a[c] = m[c].values.astype(np.float32)
    with uproot.recreate(os.path.join(OUT, os.path.basename(f))) as o:
        o["Events"] = {k: v for k, v in a.items() if v.ndim == 1}
    print(g, len(q), "electrons,", len(t.keys()), "->", len(t.keys()) + len(new), "branches, added", new, flush=True)
