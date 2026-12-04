"""6-class separation per model (test slice, all electrons): accuracy, one-vs-rest AUCs, background-vs-background AUCs.
Run from this folder after make_plots.py has built joined.parquet."""
import numpy as np, pandas as pd, make_plots as mp
from sklearn.metrics import roc_auc_score

MODELS = ("S", "v6", "v5 long", "v5aux", "v5aux mdmm", "v5aux TT v3", "v5aux DSCB", "v5", "v5 seed B", "v2base", "v2base seed B", "v5 noES", "R0")
df = mp.load()
pre = ((df["Lepton_pt"] > 10) & (df["Lepton_eta"].abs() < 2.4) & (df["Lepton_miniPFRelIso_all"] < 0.4)
       & (df["Lepton_sip3d_sig"].abs() < 8) & (df["Lepton_dxy"].abs() < 0.05) & (df["Lepton_dz"].abs() < 0.1)).values
C = mp.CLASSES
y = np.argmax(np.stack([df[c].values for c in C], 1), 1)
rows = []
for name in MODELS:
    p = np.stack([df[f"{name}_{c}"].values for c in C], 1)
    r = dict(model=name, acc_all=np.mean(p.argmax(1) == y), acc_presel=np.mean(p[pre].argmax(1) == y[pre]))
    for i, c in enumerate(C):
        r[f"AUC {c}"] = roc_auc_score(y == i, p[:, i])
    for a, b in (("b", "c"), ("conversion", "fake"), ("b", "fake"), ("c", "fake")):
        ia, ib = C.index(a), C.index(b); m = (y == ia) | (y == ib)
        r[f"{a} vs {b}"] = roc_auc_score(y[m] == ia, p[m, ia] / (p[m, ia] + p[m, ib] + 1e-12))
    rows.append(r)
t = pd.DataFrame(rows).set_index("model")
t.to_csv("six_class_table.csv", float_format="%.5f")
pd.set_option("display.width", 250)
print(t.round(5).to_string())
ref = t.loc[["v5", "v5 seed B"]].mean()
print("\nminus mean of the 2 v5 seeds:")
print((t.loc[["S", "v6", "v5 long", "v5aux", "v5aux mdmm", "v5aux TT v3", "v5aux DSCB"]] - ref).T.round(5).to_string())
print("\nv5 seed spread:")
print((t.loc["v5"] - t.loc["v5 seed B"]).abs().round(5).to_string())
