"""Extra columns for the frozen test electrons (all models use the same test files): reads COLS from every file of the
frozen test lists (test slice event % 10 >= 9) and writes one friend parquet per test group, key (event_no, luminosityBlock,
Lepton_pt). make_plots.load() joins them when they exist.  python scripts/make_test_friends.py <testlist dir> <out dir>"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TL, OUT = sys.argv[1], sys.argv[2]
COLS = ["Lepton_fbrem", "Lepton_scFbrem", "Lepton_scEta"]
os.makedirs(OUT, exist_ok=True)


def read(u):
    with fsspec.open(u, "rb") as f:
        t = pq.ParquetFile(f).read(columns=["event", "luminosityBlock", "Lepton_pt"] + COLS).to_pandas()
    return t[t["event"] % 10 >= 9]


for g in ("dy1", "dy2", "dy3", "tt1", "tt2", "tt3"):
    files = [l.strip() for l in open(os.path.join(TL, f"{g}.txt")) if l.strip()]
    with ThreadPoolExecutor(32) as ex:
        d = pd.concat(ex.map(read, files), ignore_index=True)
    d = d.rename(columns={"event": "event_no"})
    d["event_no"] = d["event_no"].astype(np.int64)
    d["luminosityBlock"] = d["luminosityBlock"].astype(np.int64)
    n = len(d)
    d = d.drop_duplicates(["event_no", "luminosityBlock", "Lepton_pt"], keep=False)
    d.to_parquet(os.path.join(OUT, f"{g}.parquet"))
    print(g, len(files), "files,", n, "test electrons,", n - len(d), "dropped as duplicate keys", flush=True)
