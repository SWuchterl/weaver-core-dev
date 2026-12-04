"""Read every branch of every pred*.root in a folder; report unreadable branches, NaN/inf, and row counts. Exit 1 on any problem.
Usage: python3 scripts/check_pred_branches.py predict/<prefix>/epoch<N>"""
import glob, sys
import numpy as np
import uproot

bad = 0
files = sorted(glob.glob(sys.argv[1] + "/pred*.root"))
if not files:
    print("NO pred*.root in", sys.argv[1]); sys.exit(1)
for f in files:
    t = uproot.open(f)["Events"]
    for b in t.keys():
        try:
            a = t[b].array(library="np")
        except Exception as e:  # noqa: BLE001
            print(f"UNREADABLE {f}:{b}: {e}"); bad += 1; continue
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            print(f"NONFINITE {f}:{b}: {np.count_nonzero(~np.isfinite(a))} entries"); bad += 1
    print(f"{f}: {t.num_entries} rows, {len(t.keys())} branches")
print("BRANCH_CHECK", "OK" if not bad else f"FAILED ({bad})")
sys.exit(1 if bad else 0)
