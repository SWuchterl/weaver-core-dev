"""Sketch of option C (joint calorimeter stage 1), and where showers meet in v5, C and S. Proposal, not built."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, RED, GREEN, VIOLET, GREY, ORANGE = "#5790fc", "#e42536", "#228b22", "#7a21dd", "#9c9ca1", "#f89c20"
fig = plt.figure(figsize=(24, 17))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, t, col="black", fs=12.5, alpha="22", bold=False, fc=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.002,rounding_size=0.006",
                                fc=fc or (col + alpha if col != "black" else "white"), ec=col, lw=1.5))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arr(x0, y0, x1, y1, c="black"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=c))


def note(x, y, t, fs=11):
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, color="#555555", style="italic")


ax.text(0.5, 0.99, "Option C: joint calorimeter encoder — showers talk at the hit level (proposal, not built)", ha="center", va="top",
        fontsize=19, fontweight="bold")
# inputs
xs = {"RH": 0.14, "RHO": 0.32, "HH": 0.50, "ES": 0.68}
cols = {"RH": BLUE, "RHO": BLUE, "HH": RED, "ES": GREEN}
txt = {"RH": "RH crystals (25 feat.)\n≤ 64, mean 11", "RHO": "RHO crystals (15 feat.)\n≤ 48, mean 13",
       "HH": "HH hits (8 feat.)\n≤ 48, mean 15\n(masked below 20 GeV / dropout)", "ES": "ES strips (7 feat.)\n≤ 128, mean 9"}
for k, x in xs.items():
    box(x, 0.915, 0.15, 0.06, txt[k], cols[k], fs=12)
    box(x, 0.84, 0.15, 0.045, f"BN → Linear → 64\n+ type embedding ({k})", cols[k], fs=11.5, alpha="11")
    arr(x, 0.885, x, 0.863)
    arr(x, 0.817, 0.41 + (x - 0.41) * 0.35, 0.785)
box(0.41, 0.765, 0.62, 0.035, "concatenate all calorimeter hits:  (N, L = nRH + nRHO + nHH + nES ≈ 48 mean, 64)", fs=12.5)
box(0.41, 0.69, 0.62, 0.075,
    "pair bias per head (MLP → 4 heads), from common (η, φ) relative to the lepton:\n"
    "ΔR / crystal size  |  detector-pair type (RH-RH, RH-HH, HH-ES, ...)  |  same cluster (RH/RHO: clIdx, ES: ESC)\n"
    "|Δi1|, |Δi2| for ECAL-ECAL pairs  |  |Δdepth| for HCAL-HCAL pairs   (optional: mask pairs with ΔR > 0.15)", fs=11.5)
arr(0.41, 0.747, 0.41, 0.728)
box(0.41, 0.605, 0.62, 0.05, "STAGE 1 (joint): 2 × self-attention block over ALL hits  (dim 64, 4 heads × 16)\n"
    "→ crystal ↔ HCAL ↔ preshower: the shower is seen as one object", VIOLET, alpha="22", fs=13)
arr(0.41, 0.652, 0.41, 0.631)
note(0.41, 0.565, "hit embeddings (N, L, 64), all detectors in one space")
# stage 2
box(0.41, 0.50, 0.62, 0.075,
    "STAGE 2 (as v5, one decoder): queries = CL rows (≤ 12) + halo + HCAL query + ESC rows (≤ 48)\n"
    "keys = all hit embeddings + lepton key;  bias: CL ↔ its crystals (member), distance;  ESC ↔ its strips;\n"
    "HCAL query ↔ HH hits;  2 × [ cross-attention + self-attention among the queries ]  (dim 64)", VIOLET, alpha="11", fs=11.5)
arr(0.41, 0.545, 0.41, 0.538)
for x, t, c in ((0.18, "CL tokens\n(1 per cluster)", BLUE), (0.34, "halo token", BLUE), (0.50, "HCAL token", RED), (0.66, "ESC tokens", GREEN)):
    box(x, 0.405, 0.13, 0.045, t + " → 192", c, fs=11.5, alpha="33")
    arr(0.41 + (x - 0.41) * 0.6, 0.462, x, 0.428)
note(0.41, 0.365, "→ main stage as in v5 (ParT v2-small, ~40 tokens per electron), plus CPF, NPF, LT, SV, lepton")
# cost box right
box(0.87, 0.66, 0.21, 0.42,
    "Cost (mean per electron)\n\n"
    "stage-1 pairs:\n  v5: 24² + 15² + 9² ≈ 880\n  C:  48² ≈ 2 300  (× 2.6)\n\n"
    "stage 1 + 2 ≈ 10 % of v5 time\n→ estimated +5-10 % total\n\n"
    "main stage unchanged (~40 tokens)\n\n"
    "parameters: ~0.3 M (as v5 encoders)", fs=12.5)
box(0.87, 0.385, 0.21, 0.12, "Risk: HCAL presence below 20 GeV\nfollows the MiniAOD storage rule\n→ mask HH below 20 GeV (as S)\n"
    "or keep the 30 % HH dropout", RED, alpha="11", fs=11.5)

# ============ where showers meet: v5 / C / S
ax.text(0.5, 0.31, "Where do the showers meet?", ha="center", fontsize=17, fontweight="bold")
panels = [(0.17, "v5 (today)", ["ECAL enc.", "HCAL enc.", "ES enc."], "separate encoders;\nmeet only as objects in the main stage",
           "main stage ~40 tokens · 7.5 ms"),
          (0.5, "C (proposal)", ["joint encoder (all hits)"], "meet at the hit level\nin a small encoder (dim 64)",
           "main stage ~40 tokens · est. +5-10 %"),
          (0.83, "S (training now)", ["all hits = main-stage tokens"], "meet at the hit level\nin the full main stage (dim 192, 8 layers)",
           "main stage ~88 tokens (p99 259) · ~4× training time")]
for x, title, encs, how, cost in panels:
    ax.text(x, 0.275, title, ha="center", fontsize=15, fontweight="bold")
    n = len(encs)
    for i, e in enumerate(encs):
        xe = x + (i - (n - 1) / 2) * 0.085
        box(xe, 0.215, 0.08 if n > 1 else 0.2, 0.04, e, VIOLET if n == 1 else ["#5790fc", "#e42536", "#228b22"][i], fs=11, alpha="22")
        arr(xe, 0.193, x, 0.15)
    box(x, 0.125, 0.2, 0.04, "main stage", VIOLET, fs=12, alpha="11")
    note(x, 0.07, how, fs=12)
    ax.text(x, 0.025, cost, ha="center", fontsize=12, fontweight="bold")
for e in ("pdf", "png"):
    fig.savefig(f"option_C.{e}", bbox_inches="tight", dpi=170 if e == "png" else None)
