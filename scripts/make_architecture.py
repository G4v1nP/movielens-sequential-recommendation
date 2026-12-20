"""Draw the four-model architecture overview used in the report and README."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seqrec import config  # noqa: E402

C_BLUE = "#3B6FB6"
C_BG = "#EEF3FA"
C_ORANGE = "#D9822B"
C_ORANGE_BG = "#FDF1E4"
C_GREY = "#5A5F66"


def box(ax, x, y, w, h, text, fc=C_BG, ec=C_BLUE, fs=6.4):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                           linewidth=0.7, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1D1D1D",
            linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=C_GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.7, color=color, shrinkA=1, shrinkB=1))


def main():
    fig, ax = plt.subplots(figsize=(5.9, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    cols = [
        ("MLP baseline", [
            "user id u, item id i",
            "Embed 32 + 32",
            "MLP 64-128-64-1",
            "logit s(u,i)",
        ], "BCE, 4 negatives"),
        ("1D-CNN", [
            "item + rating sequence",
            "Embed 64 + 8",
            "Conv1d k=2,3,5 x32",
            "masked mean -> FC -> h",
        ], "score = h . e_i"),
        ("LSTM", [
            "item + rating sequence",
            "Embed 64 + 8",
            "LSTM hidden 64",
            "last hidden -> LN -> h",
        ], "score = h . e_i"),
        ("SASRec-lite", [
            "item + rating sequence",
            "Embed 64 + 8 + pos",
            "2x causal attention",
            "last hidden -> LN -> h",
        ], "score = h . e_i"),
    ]
    left, right = 2.0, 98.0
    gap = 2.0
    w = (right - left - gap * 3) / 4
    for i, (title, rows, foot) in enumerate(cols):
        x = left + i * (w + gap)
        ax.text(x + w / 2, 43.0, title, ha="center", va="center", fontsize=7.4,
                fontweight="bold", color=C_BLUE)
        ys = [31.0, 23.0, 14.5, 6.0]
        hs = [5.3, 6.2, 6.8, 6.0]
        for row, y, h in zip(rows, ys, hs):
            box(ax, x + 1.2, y, w - 2.4, h, row,
                fc=C_BG if i else "#F4F4F6", ec=C_BLUE if i else C_GREY, fs=6.0)
        for a, b in zip(range(3), range(1, 4)):
            arrow(ax, x + w / 2, ys[a] - 0.35, x + w / 2, ys[b] + hs[b] + 0.35)
        ax.text(x + w / 2, 1.8, foot, ha="center", va="center", fontsize=6.2, color=C_ORANGE)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.02)
    fig.savefig(config.FIG_DIR / "architecture.png", dpi=300)
    fig.savefig(config.FIG_DIR / "architecture.svg")
    plt.close(fig)
    print("saved", config.FIG_DIR / "architecture.png")


if __name__ == "__main__":
    main()
