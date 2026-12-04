"""Sketch of the v5 electron tagger (from networks/ParticleTransformerElectronV5.py, settings of ParT_electron_v5.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, RED, PURPLE, GREY, VIOLET, GREEN = "#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd", "#228b22"
fig = plt.figure(figsize=(22, 12.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, t, fc="white", ec="black", fs=13, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.003,rounding_size=0.01", fc=fc, ec=ec, lw=1.6))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arr(x0, y0, x1, y1, c="black", t=None, fs=11, dy=0.015):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=c))
    if t:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, t, ha="center", fontsize=fs, color=c)


# column headers
for x, t in ((0.075, "Inputs (hits)"), (0.255, "Stage 1: hit encoder\n(self-attention over hits)"),
             (0.475, "Stage 2: parent objects read the hits\n(cross-attention + self-attention)"), (0.68, "Tokens to\nthe main stage"),
             (0.87, "Main stage: ParT v2-small")):
    ax.text(x, 0.975, t, ha="center", va="top", fontsize=15, fontweight="bold")

# ECAL
Y = 0.78
box(0.075, Y, 0.13, 0.11, "RH crystals (≤ 64)\n+ RHO crystals (≤ 48)\nmean 11 + 13", fc=BLUE + "22", ec=BLUE)
box(0.255, Y, 0.17, 0.15, "embed → 64\n2 × self-attention, 4 heads\npair bias: |Δi1|, |Δi2|, same region,\nsame cluster, both RH", fc=BLUE + "22", ec=BLUE, fs=12)
box(0.475, Y, 0.22, 0.17, "queries: CL rows (≤ 12, mean 3.7) + halo\nkeys: crystals + lepton\nbias: member of CL, distance,\nunlinked crystal → halo\n2 × [cross-attn + self-attn among queries]", fc=BLUE + "22", ec=BLUE, fs=12)
arr(0.14, Y, 0.17, Y)
arr(0.34, Y, 0.365, Y)
box(0.075, 0.62, 0.13, 0.07, "CL scalars (16)\nper cluster", fc="#eeeeee")
arr(0.14, 0.62, 0.365, 0.73, c="#666666")
ax.text(0.20, 0.655, "initial queries", fontsize=11, color="#666666")
box(0.68, 0.84, 0.15, 0.06, "CL tokens (1 per cluster)", fc=BLUE + "33", ec=BLUE, fs=12)
box(0.68, 0.765, 0.15, 0.05, "halo token (1)", fc=BLUE + "33", ec=BLUE, fs=12)
arr(0.585, 0.80, 0.605, 0.835)
arr(0.585, 0.77, 0.605, 0.765)
# HCAL
Y = 0.52
box(0.075, Y, 0.13, 0.09, "HH hits (≤ 48)\nmean 15", fc=RED + "22", ec=RED)
box(0.255, Y, 0.17, 0.12, "embed → 32\n1 × self-attention, 4 heads\npair bias: |Δdepth|, distance", fc=RED + "22", ec=RED, fs=12)
box(0.475, Y, 0.22, 0.14, "queries: CL tokens (from ECAL) + HCAL query\nkeys: HH hits + null key\nbias: −w · distance (towers)\n1 × cross-attn\ntraining: drop all HH of 30 % of e", fc=RED + "22", ec=RED, fs=12)
arr(0.14, Y, 0.17, Y)
arr(0.34, Y, 0.365, Y)
arr(0.475, 0.69, 0.475, 0.595, c=BLUE)
box(0.68, 0.585, 0.15, 0.06, "+ HCAL vector (32)\nadded to each CL token", fc=RED + "33", ec=RED, fs=12)
box(0.68, 0.505, 0.15, 0.05, "HCAL token (1)\n+ \"HH present\" flag", fc=RED + "33", ec=RED, fs=12)
arr(0.585, 0.54, 0.605, 0.58)
arr(0.585, 0.51, 0.605, 0.505)
arr(0.68, 0.615, 0.68, 0.81, c=RED)
# ES
Y = 0.30
box(0.075, Y, 0.13, 0.09, "ES strips (≤ 128)\nmean 9", fc=GREEN + "22", ec=GREEN)
box(0.255, Y, 0.17, 0.12, "embed → 32\n1 × self-attention, 4 heads\npair bias: same plane, distance,\nsame cluster", fc=GREEN + "22", ec=GREEN, fs=12)
box(0.475, Y, 0.22, 0.12, "queries: ES clusters (ESC ≤ 48, mean 4)\nkeys: strips + null key\nbias: member of ESC\n1 × cross-attn", fc=GREEN + "22", ec=GREEN, fs=12)
arr(0.14, Y, 0.17, Y)
arr(0.34, Y, 0.365, Y)
box(0.68, Y, 0.15, 0.06, "ESC tokens (1 per ES cluster)", fc=GREEN + "33", ec=GREEN, fs=12)
arr(0.585, Y, 0.605, Y)
# direct tokens
Y = 0.12
box(0.075, Y, 0.13, 0.15, "CPF (≤ 48), NPF (≤ 24)\nLT (≤ 8), SV (≤ 4)\nlepton (1)", fc="#eeeeee")
box(0.37, Y, 0.38, 0.07, "no sub-encoder: embedding MLP → 192 per token", fc="#eeeeee", fs=12)
arr(0.14, Y, 0.18, Y)
box(0.68, Y, 0.15, 0.07, "CPF, NPF, LT, SV,\nlepton tokens", fc="#dddddd", fs=12)
arr(0.56, Y, 0.605, Y)
# projections + main stage
ax.text(0.68, 0.205, "all tokens projected to 192,\nmean ~40 tokens (p99 91)", ha="center", fontsize=12, style="italic")
box(0.87, 0.53, 0.18, 0.62, "Token sequence\n(type id per token: 9 types)\n\npair features per token pair\n(ln kT, ln z, ln ΔR, ln m²,\n+ type bias, diagonal gate)\n\n8 × attention block\n(8 heads, 192 / 256 / 192)\n\n2 × class-token block\n\n→ 6 class logits\n(prompt, tau, b, c,\nconversion, fake)",
    fc=VIOLET + "18", ec=VIOLET, fs=13)
for y in (0.84, 0.765, 0.505, 0.30, 0.12):
    arr(0.755, y, 0.78, max(min(y, 0.83), 0.23), c="#666666")
ax.text(0.5, 0.012, "v5: 5.33 M parameters, 386 MFLOP / e, 7.5 ms / e (ONNX, 1 CPU thread).  R0 = no stage 1/2 (CL scalars as tokens);  "
        "ECAL only = no HCAL, no ES branch;  noES = no ES branch.", ha="center", fontsize=12.5, style="italic")
import sys
if "--params" in sys.argv:
    K = dict(fontsize=12.5, color="#c00000", fontweight="bold", ha="center", va="top")
    # input lengths (yaml)
    ax.text(0.075, 0.715, "yaml length: RH 64, RHO 48", **K)
    ax.text(0.075, 0.468, "yaml length: HH 48", **K)
    ax.text(0.075, 0.248, "yaml length: ES 128", **K)
    ax.text(0.075, 0.037, "yaml lengths: 48 / 24 / 8 / 4", **K)
    # stage 1
    ax.text(0.255, 0.697, "ecal_layers=2, ecal_dim=64, ecal_heads=4", **K)
    ax.text(0.255, 0.454, "1 layer (fixed in code), sub_dim=32, sub_heads=4", **K)
    ax.text(0.255, 0.234, "1 layer (fixed in code), sub_dim=32, sub_heads=4", **K)
    # stage 2
    ax.text(0.475, 0.683, "ecal_dec_layers=2", **K)
    ax.text(0.475, 0.444, "1 cross-attn (fixed in code), hh_dropout=0.3", **K)
    ax.text(0.475, 0.234, "1 cross-attn (fixed in code)", **K)
    # output tokens
    ax.text(0.68, 0.905, "n_out per CL  (now 1; new option)", **K)
    ax.text(0.68, 0.733, "n_out halo tokens", **K)
    ax.text(0.68, 0.475, "n_out HCAL tokens", **K)
    ax.text(0.68, 0.265, "n_out per ES cluster", **K)
    # main stage
    ax.text(0.87, 0.215, "embed_dims=192/256/192, num_layers=8,\nnum_heads=8, num_cls_layers=2,\npair_embed_dims=64/64/64", **K)
    ax.text(0.5, 0.045, "red: settings (option names in ParT_electron_v5.py / yaml)", ha="center", fontsize=13, color="#c00000")
for e in ("pdf", "png"):
    fig.savefig(f"v5_architecture{'_params' if '--params' in sys.argv else ''}.{e}", bbox_inches="tight", dpi=200 if e == "png" else None)
