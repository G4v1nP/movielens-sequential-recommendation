"""Generate result figures from result CSV/JSON files (run after experiments)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seqrec import config  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "svg.fonttype": "none",
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

C = {"MLP": "#8A8F98", "CNN1D": "#3B6FB6", "LSTM": "#D9822B", "SASRec": "#4C956C",
     "Fusion": "#7B5EA7", "GAN": "#B5524C", "Rand": "#C9A227"}
LABEL = {"MLP": "MLP", "CNN1D": "1D-CNN", "LSTM": "LSTM", "SASRec": "SASRec",
         "FusionLSTM": "Fusion-LSTM", "FusionSASRec": "Fusion-SASRec"}


def savefig(fig, name):
    fig.savefig(config.FIG_DIR / f"{name}.png")
    fig.savefig(config.FIG_DIR / f"{name}.svg")
    plt.close(fig)


def fig_training_curves():
    models = ["MLP", "CNN1D", "LSTM", "SASRec"]
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 1.85))
    for m in models:
        p = config.LOG_DIR / f"{m}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        axes[0].plot(df["epoch"], df["val_ndcg@10"], marker="o", ms=2.2, lw=1.1,
                     color=C[m], label=LABEL[m])
        axes[1].plot(df["epoch"], df["train_loss"], lw=1.1, color=C[m], label=LABEL[m])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation NDCG@10")
    axes[0].set_title("(a) Validation NDCG@10", loc="left")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training loss")
    axes[1].set_title("(b) Training loss", loc="left")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "training_curves")


def fig_model_comparison():
    df = pd.read_csv(config.RESULTS_DIR / "analysis_summary.csv")
    core = ["MLP", "CNN1D", "LSTM", "SASRec"]
    df = df[df["model"].isin(core)].set_index("model").loc[core].reset_index()
    base = pd.read_csv(config.RESULTS_DIR / "baseline_metrics.csv")
    pop = base[(base["model"] == "MostPop") & (base["split"] == "test")].iloc[0]
    names = [LABEL[m] for m in df["model"]] + ["MostPop"]
    colors = [C[m] for m in df["model"]] + ["#C4C4C4"]
    auc = list(df["test_auc"]) + [pop["auc"]]
    map10 = list(df["test_map@10"]) + [pop["map@10"]]
    ndcg = list(df["test_ndcg@10"]) + [pop["ndcg@10"]]

    fig, axes = plt.subplots(1, 2, figsize=(5.9, 1.95))
    x = np.arange(len(names))
    axes[0].bar(x, auc, color=colors, width=0.68)
    axes[0].set_ylim(0.80, 0.92)
    axes[0].set_ylabel("Test AUC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_title("(a) Test AUC", loc="left")
    for xi, v in zip(x, auc):
        axes[0].text(xi, v + 0.0008, f"{v:.4f}", ha="center", va="bottom", fontsize=5.8)

    w = 0.38
    axes[1].bar(x - w / 2, map10, w, color="#9DB8DC", label="MAP@10")
    axes[1].bar(x + w / 2, ndcg, w, color="#3B6FB6", label="NDCG@10")
    axes[1].set_ylim(0.0, 0.58)
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_title("(b) Test ranking metrics", loc="left")
    axes[1].legend(frameon=False, loc="upper left")
    for xi, v in zip(x, ndcg):
        axes[1].text(xi + w / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6)
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "model_comparison")


def fig_cold_start():
    p = config.RESULTS_DIR / "slice_metrics.csv"
    if not p.exists():
        return
    slices = pd.read_csv(p)
    pairs = [("LSTM", "FusionLSTM", "Fusion-LSTM", C["LSTM"], C["Fusion"]),
             ("SASRec", "FusionSASRec", "Fusion-SASRec", C["SASRec"], C["Fusion"])]
    pairs = [pr for pr in pairs if pr[1] in set(slices["model"])]
    if not pairs:
        return
    buckets = ["0", "1-4", "5-19", "20+", "all"]
    labels = ["0", "1-4", "5-19", "20+", "All"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.9, 1.85), sharey=True)
    if len(pairs) == 1:
        axes = [axes]
    for ax, (base_m, fus_m, fus_label, c1, c2) in zip(axes, pairs):
        a = slices[slices["model"] == base_m].set_index("bucket").loc[buckets, "ndcg@10"]
        b = slices[slices["model"] == fus_m].set_index("bucket").loc[buckets, "ndcg@10"]
        x = np.arange(len(buckets))
        w = 0.38
        ax.bar(x - w / 2, a, w, color=c1, label=LABEL.get(base_m, base_m))
        ax.bar(x + w / 2, b, w, color=c2, label=fus_label)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Train ratings of the test movie")
        ax.set_title(f"{LABEL.get(base_m, base_m)} vs {fus_label}", loc="left", fontsize=7.5)
        ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    axes[0].set_ylabel("Test NDCG@10")
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "cold_start_slice")


def fig_gan_aug():
    p = config.RESULTS_DIR / "gan_aug_LSTM.csv"
    if not p.exists():
        return
    df = pd.read_csv(p).set_index("model")
    summary = pd.read_csv(config.RESULTS_DIR / "analysis_summary.csv").set_index("model")
    rows = [("LSTM", summary.loc["LSTM"], C["LSTM"])]
    rows.append(("+GAN mixed", df.loc["LSTM+GAN"], C["GAN"]))
    rows.append(("+Rand mixed", df.loc["LSTM+Rand"], C["Rand"]))
    for tag, name, color in [("LSTM+GAN+FT", "GAN pre + FT", "#7B3F3A"),
                             ("LSTM+Rand+FT", "Rand pre + FT", "#8A8F98")]:
        mp = config.RESULTS_DIR / f"metrics_{tag}.json"
        if mp.exists():
            s = json.loads(mp.read_text())
            rows.append((name, {"test_auc": s["test"]["auc"], "test_map@10": s["test"]["map@10"],
                                "test_ndcg@10": s["test"]["ndcg@10"]}, color))
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.0))
    x = np.arange(len(rows))
    colors = [r[2] for r in rows]
    axes[0].bar(x, [r[1]["test_auc"] for r in rows], color=colors, width=0.62)
    axes[0].set_ylim(0.86, 0.91)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r[0] for r in rows], fontsize=6.0)
    axes[0].set_ylabel("Test AUC")
    axes[0].set_title("(a) Test AUC", loc="left")
    for xi, r in zip(x, rows):
        axes[0].text(xi, r[1]["test_auc"] + 0.001, f"{r[1]['test_auc']:.4f}", ha="center", va="bottom", fontsize=5.6)
    w = 0.36
    axes[1].bar(x - w / 2, [r[1]["test_map@10"] for r in rows], w, color="#9DB8DC", label="MAP@10")
    axes[1].bar(x + w / 2, [r[1]["test_ndcg@10"] for r in rows], w, color="#3B6FB6", label="NDCG@10")
    axes[1].set_ylim(0.38, 0.52)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r[0] for r in rows], fontsize=6.0)
    axes[1].set_ylabel("Score")
    axes[1].set_title("(b) Ranking metrics", loc="left")
    axes[1].legend(frameon=False, fontsize=6.2, loc="upper left")
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "gan_augmentation")


if __name__ == "__main__":
    fig_training_curves()
    fig_model_comparison()
    fig_cold_start()
    fig_gan_aug()
    print("figures written to", config.FIG_DIR)
