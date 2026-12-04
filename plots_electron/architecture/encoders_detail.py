"""Detailed sketch of the 3 v5 calorimeter encoders (layers, dims, shapes), from networks/ParticleTransformerElectronV5.py.
N = electrons in the batch, Lc / Lh / Ls = crystals / HCAL hits / ES strips, K = clusters (CL), Ke = ES clusters (ESC)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, RED, GREEN, VIOLET, GREY = "#5790fc", "#e42536", "#228b22", "#7a21dd", "#9c9ca1"
fig = plt.figure(figsize=(26, 17))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, t, col, fs=12.5, alpha="22", bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.002,rounding_size=0.006",
                                fc=col + alpha if col.startswith("#") else col, ec=col if col.startswith("#") else "black", lw=1.4))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arr(x0, y0, x1, y1, c="black", t=None, fs=11):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=c))
    if t:
        ax.text((x0 + x1) / 2 + 0.004, (y0 + y1) / 2, t, ha="left", va="center", fontsize=fs, color="#555555")


def shape(x, y, t):
    ax.text(x, y, t, ha="center", va="center", fontsize=11, color="#555555", style="italic")


def stage(x, y0, y1, t):
    ax.plot([x, x], [y0, y1], color="#bbbbbb", lw=6, solid_capstyle="butt", zorder=0)
    ax.text(x - 0.006, (y0 + y1) / 2, t, rotation=90, ha="right", va="center", fontsize=13, color="#888888", fontweight="bold")


W = 0.25
# ============ ECAL
X = 0.14
ax.text(X, 0.985, "ECAL encoder  (~243 k parameters)", ha="center", va="top", fontsize=17, fontweight="bold", color=BLUE)
box(X - 0.065, 0.93, 0.11, 0.045, "RH features (25)\nper crystal, ≤ 64", BLUE)
box(X + 0.065, 0.93, 0.11, 0.045, "RHO features (15)\nper crystal, ≤ 48", BLUE)
box(X - 0.065, 0.865, 0.11, 0.04, "BatchNorm(25)\nLinear 25 → 64", "white")
box(X + 0.065, 0.865, 0.11, 0.04, "BatchNorm(15)\nLinear 15 → 64", "white")
arr(X - 0.065, 0.907, X - 0.065, 0.886)
arr(X + 0.065, 0.907, X + 0.065, 0.886)
box(X, 0.81, W, 0.035, "concatenate crystals:  (N, Lc = nRH + nRHO, 64)", "white")
arr(X - 0.065, 0.845, X - 0.03, 0.828)
arr(X + 0.065, 0.845, X + 0.03, 0.828)
box(X, 0.755, W, 0.045, "embed: LayerNorm → Linear 64→64 → GELU → Linear 64→64\npair bias MLP: 5 → 16 → 4 (one bias per head)", "white", fs=11.5)
arr(X, 0.792, X, 0.778)
ax.text(X, 0.712, "geometry per crystal pair: |Δi1|, |Δi2|, same region, same cluster, both RH", ha="center", fontsize=10.5,
        color="#555555", bbox=dict(fc="white", ec="none", pad=1))
box(X, 0.665, W, 0.05, "2 × self-attention block  (dim 64, 4 heads × 16)\n+ pair bias, padded crystals masked", BLUE, alpha="33")
arr(X, 0.732, X, 0.69)
shape(X, 0.627, "crystal embeddings (N, Lc, 64)")
stage(0.01, 0.62, 0.95, "STAGE 1")
# stage 2 ECAL
box(X - 0.07, 0.575, 0.12, 0.05, "CL features (16), ≤ 12\nBN → Linear 16→64\n→ GELU → Linear 64→64", "white", fs=11)
box(X + 0.07, 0.575, 0.10, 0.05, "halo query\n(learned, 1 × 64)", "white", fs=11)
shape(X, 0.535, "queries (N, K + 1, 64)")
box(X + 0.0, 0.49, W, 0.04, "keys / values: crystals (N, Lc, 64) + lepton key\n(lepton token 192 → Linear → 64)", "white", fs=11)
box(X, 0.425, W, 0.06, "attention bias (3 learned scalars):\nCL query × crystal: w0·member − softplus(w1)·asinh(ΔR / 0.0174)\nhalo query × unlinked crystal: w2;  lepton key: 0", "white", fs=10.5)
box(X, 0.35, W, 0.06, "2 × [ cross-attention block (queries ← crystals + lepton)\n       + self-attention block among the K + 1 queries ]\n(dim 64, 4 heads × 16)", BLUE, alpha="33")
arr(X, 0.395, X, 0.38)
arr(X, 0.47, X, 0.455)
arr(X, 0.51, X, 0.505)
shape(X, 0.307, "(N, K, 64) CL tokens   +   (N, 1, 64) halo token")
stage(0.01, 0.30, 0.6, "STAGE 2")
box(X - 0.06, 0.255, 0.12, 0.045, "CL: concat HCAL vector (32)\n→ Linear 96 → 192", BLUE, alpha="33", fs=11.5)
box(X + 0.075, 0.255, 0.10, 0.045, "halo:\nLinear 64 → 192", BLUE, alpha="33", fs=11.5)
arr(X - 0.06, 0.296, X - 0.06, 0.279)
arr(X + 0.075, 0.296, X + 0.075, 0.279)
shape(X, 0.21, "→ main stage: K CL tokens + 1 halo token (192 each)")

# ============ HCAL
X = 0.45
ax.text(X, 0.985, "HCAL encoder  (~28 k parameters)", ha="center", va="top", fontsize=17, fontweight="bold", color=RED)
box(X, 0.93, 0.13, 0.045, "HH features (8)\nper HCAL hit, ≤ 48", RED)
box(X, 0.865, 0.13, 0.04, "BatchNorm(8)\nLinear 8 → 32", "white")
arr(X, 0.907, X, 0.886)
box(X, 0.79, W, 0.045, "embed: LayerNorm → Linear 32→32 → GELU → Linear 32→32\npair bias MLP: 2 → 16 → 4", "white", fs=11.5)
arr(X, 0.845, X, 0.813)
ax.text(X, 0.75, "geometry per hit pair: |Δdepth|, ΔR / 0.087 (towers)", ha="center", fontsize=10.5, color="#555555", bbox=dict(fc="white", ec="none", pad=1))
box(X, 0.665, W, 0.05, "1 × self-attention block  (dim 32, 4 heads × 8)\n+ pair bias, padded hits masked", RED, alpha="33")
arr(X, 0.767, X, 0.69)
shape(X, 0.627, "hit embeddings (N, Lh, 32)")
box(X - 0.07, 0.575, 0.12, 0.05, "CL tokens from ECAL (64)\nLinear 64 → 32", "white", fs=11)
box(X + 0.07, 0.575, 0.10, 0.05, "HCAL query\n(learned, 1 × 32)", "white", fs=11)
shape(X, 0.535, "queries (N, K + 1, 32)")
box(X, 0.49, W, 0.04, "keys / values: HH hits (N, Lh, 32) + null key (learned 32)", "white", fs=11)
box(X, 0.425, W, 0.06, "attention bias (1 learned scalar):\nCL query × hit: −softplus(w)·ΔR / 0.087;  HCAL query: 0\ntraining: all HH of 30 % of the electrons dropped", "white", fs=10.5)
box(X, 0.35, W, 0.06, "1 × cross-attention block  (queries ← hits + null)\n(dim 32, 4 heads × 8)\nno self-attention among queries", RED, alpha="33")
arr(X, 0.395, X, 0.38)
arr(X, 0.47, X, 0.455)
arr(X, 0.51, X, 0.505)
shape(X, 0.307, "(N, K, 32) per-CL HCAL vectors  +  (N, 1, 32) HCAL token")
box(X - 0.06, 0.255, 0.12, 0.045, "per-CL vector →\nconcatenated to CL (ECAL)", RED, alpha="33", fs=11.5)
box(X + 0.075, 0.255, 0.10, 0.045, "HCAL token + present flag\nLinear 33 → 192", RED, alpha="33", fs=11)
arr(X - 0.06, 0.296, X - 0.06, 0.279)
arr(X + 0.075, 0.296, X + 0.075, 0.279)
shape(X, 0.21, "→ main stage: 1 HCAL token (192); CL tokens carry 32 HCAL dims")

# ============ ES
X = 0.76
ax.text(X, 0.985, "ES encoder  (~26 k parameters)", ha="center", va="top", fontsize=17, fontweight="bold", color=GREEN)
box(X, 0.93, 0.13, 0.045, "ES features (7)\nper strip, ≤ 128", GREEN)
box(X, 0.865, 0.13, 0.04, "BatchNorm(7)\nLinear 7 → 32", "white")
arr(X, 0.907, X, 0.886)
box(X, 0.79, W, 0.045, "embed: LayerNorm → Linear 32→32 → GELU → Linear 32→32\npair bias MLP: 3 → 16 → 4", "white", fs=11.5)
arr(X, 0.845, X, 0.813)
ax.text(X, 0.75, "geometry per strip pair: same plane, asinh(ΔR / 0.002), same ESC", ha="center", fontsize=10.5, color="#555555", bbox=dict(fc="white", ec="none", pad=1))
box(X, 0.665, W, 0.05, "1 × self-attention block  (dim 32, 4 heads × 8)\n+ pair bias, padded strips masked", GREEN, alpha="33")
arr(X, 0.767, X, 0.69)
shape(X, 0.627, "strip embeddings (N, Ls, 32)")
box(X, 0.575, 0.16, 0.05, "ESC features (9), ≤ 48\nBatchNorm(9) → Linear 9 → 32", "white", fs=11)
shape(X, 0.535, "queries (N, Ke, 32)")
box(X, 0.49, W, 0.04, "keys / values: strips (N, Ls, 32) + null key (learned 32)", "white", fs=11)
box(X, 0.425, W, 0.06, "attention bias (1 learned scalar):\nESC query × strip: w · member of this ESC\n(no distance term)", "white", fs=10.5)
box(X, 0.35, W, 0.06, "1 × cross-attention block  (queries ← strips + null)\n(dim 32, 4 heads × 8)\nno self-attention among queries", GREEN, alpha="33")
arr(X, 0.395, X, 0.38)
arr(X, 0.47, X, 0.455)
arr(X, 0.51, X, 0.505)
shape(X, 0.307, "(N, Ke, 32) ESC tokens")
box(X, 0.255, 0.14, 0.045, "Linear 32 → 192", GREEN, alpha="33", fs=11.5)
arr(X, 0.296, X, 0.279)
shape(X, 0.21, "→ main stage: Ke ESC tokens (192 each)")

# ============ blocks legend
box(0.5, 0.115, 0.62, 0.115, "", "white")
ax.text(0.205, 0.165, "Attention block (pre-LN), dim d, h heads:", fontsize=13.5, fontweight="bold", va="center")
ax.text(0.205, 0.13, "x ← x + Linear_o( softmax( Q Kᵀ / √(d/h) + bias ) V ),   Q, K, V = Linear d→d of LayerNorm(x)   (cross: K, V from LayerNorm(keys))",
        fontsize=12.5, va="center")
ax.text(0.205, 0.10, "x ← x + FFN(x),   FFN = LayerNorm → Linear d → 2d → GELU → Linear 2d → d", fontsize=12.5, va="center")
ax.text(0.205, 0.07, "bias: additive per head; padded keys get −10⁴.   Every cross-attention has an always-valid key (lepton / null), "
        "so no query row is fully masked.", fontsize=12.5, va="center")
ax.text(0.5, 0.02, "Main stage (not shown): ParT v2-small, 192/256/192, 8 + 2 blocks, 4.48 M parameters.  Direct tokens (CPF, NPF, LT, SV, lepton): "
        "BN → 3 × (LN, Linear, GELU) → 192, 0.53 M parameters.", ha="center", fontsize=12.5, style="italic")
for e in ("pdf", "png"):
    fig.savefig(f"encoders_detail.{e}", bbox_inches="tight", dpi=170 if e == "png" else None)
