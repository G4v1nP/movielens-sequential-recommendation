"""Exploratory data analysis: summary statistics and publication-style figures.

Run from the repository root:
    PYTHONPATH=src python scripts/explore_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, load_raw  # noqa: E402

FIG = config.FIG_DIR
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "figure.dpi": 150,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_BLUE = "#3B6FB6"
C_ORANGE = "#D9822B"
C_GREEN = "#4C956C"
C_GREY = "#8A8F98"
C_RED = "#B5524C"


def save(fig, name: str, width: float):
    fig.set_size_inches(width, fig.get_size_inches()[1])
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


def main():
    ratings, movies, tags = load_raw()
    ds = build_dataset()

    user_counts = ratings.groupby("userId").size()
    item_counts = ratings.groupby("movieId").size()
    years = pd.to_datetime(ratings["timestamp"], unit="s").dt.year
    genre_counts = (movies["genres"].str.split("|").explode().value_counts().drop(labels=["(no genres listed)"], errors="ignore"))

    # --- Split and cold-start diagnostics -------------------------------------
    split = ds.split_df
    train = split[split["split"] == "train"]
    test_df = split[split["split"] == "test"].copy()
    item_train_count = train["item_idx"].value_counts()
    test_df["train_count"] = test_df["item_idx"].map(item_train_count).fillna(0).astype(int)

    # Tie diagnostics: last two ratings sharing the same timestamp
    val_df = split[split["split"] == "val"].set_index("user_idx")
    test_idx = test_df.set_index("user_idx")
    tied_last = int((val_df["timestamp"] == test_idx["timestamp"]).sum())

    stats = {
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["userId"].nunique()),
        "n_movies_catalog": int(len(movies)),
        "n_items_rated": int(ratings["movieId"].nunique()),
        "n_tags": int(len(tags)),
        "n_unique_tags": int(tags["tag"].nunique()),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_std": float(ratings["rating"].std()),
        "rating_median": float(ratings["rating"].median()),
        "year_min": int(years.min()),
        "year_max": int(years.max()),
        "matrix_density": float(len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique()) * 100),
        "ratings_per_user_median": float(user_counts.median()),
        "ratings_per_user_mean": float(user_counts.mean()),
        "ratings_per_user_min": int(user_counts.min()),
        "ratings_per_user_max": int(user_counts.max()),
        "ratings_per_item_median": float(item_counts.median()),
        "ratings_per_item_mean": float(item_counts.mean()),
        "ratings_per_item_max": int(item_counts.max()),
        "items_with_lt5_ratings": int((item_counts < 5).sum()),
        "items_with_lt5_share": float((item_counts < 5).mean() * 100),
        "tied_last_two_users": tied_last,
        "tied_last_two_share": float(tied_last / ds.n_users * 100),
        "split_train": int((split["split"] == "train").sum()),
        "split_val": int((split["split"] == "val").sum()),
        "split_test": int((split["split"] == "test").sum()),
        "train_samples_next_item": int(len(ds.sample_target)),
        "test_pos_train_count_buckets": {
            "0": int((test_df["train_count"] == 0).sum()),
            "1-4": int(((test_df["train_count"] >= 1) & (test_df["train_count"] <= 4)).sum()),
            "5-19": int(((test_df["train_count"] >= 5) & (test_df["train_count"] <= 19)).sum()),
            "20+": int((test_df["train_count"] >= 20).sum()),
        },
        "genre_counts": {k: int(v) for k, v in genre_counts.sort_values(ascending=False).items()},
    }
    with open(config.RESULTS_DIR / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # --- Figure: rating distribution (2.9 in wide) ---------------------------
    fig, ax = plt.subplots()
    levels = np.arange(0.5, 5.01, 0.5)
    counts = [int((ratings["rating"] == lv).sum()) for lv in levels]
    bars = ax.bar([f"{lv:g}" for lv in levels], np.array(counts) / 1000.0,
                  color=[C_BLUE if lv != 3.0 and lv != 4.0 else C_ORANGE for lv in levels], width=0.72)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count (thousands)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.set_size_inches(2.95, 1.9)
    save(fig, "eda_rating_dist", 2.95)

    # --- Figure: user activity vs item popularity (log-log) ------------------
    fig, axes = plt.subplots(1, 2, sharey=False)
    fig.set_size_inches(5.9, 1.95)
    u_sorted = np.sort(user_counts.to_numpy())[::-1]
    i_sorted = np.sort(item_counts.to_numpy())[::-1]
    axes[0].loglog(np.arange(1, len(u_sorted) + 1), u_sorted, color=C_BLUE, lw=1.1)
    axes[0].set_xlabel("User rank (log)")
    axes[0].set_ylabel("Ratings per user (log)")
    axes[0].set_title("(a) User activity", loc="left", fontsize=8)
    axes[1].loglog(np.arange(1, len(i_sorted) + 1), i_sorted, color=C_ORANGE, lw=1.1)
    axes[1].set_xlabel("Item rank (log)")
    axes[1].set_ylabel("Ratings per item (log)")
    axes[1].set_title("(b) Item popularity", loc="left", fontsize=8)
    axes[1].axhline(5, color=C_GREY, lw=0.7, ls="--")
    axes[1].text(1.3, 5.8, "5 ratings", color=C_GREY, fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "eda_activity_longtail", 5.9)

    # --- Figure: temporal activity -------------------------------------------
    fig, ax = plt.subplots()
    yr = years.value_counts().sort_index()
    ax.bar(yr.index.astype(str), yr.values / 1000.0, color=C_GREEN, width=0.75)
    ax.set_xticks(range(0, len(yr), 3))
    ax.set_xticklabels([str(y) for y in yr.index[::3]])
    ax.set_xlabel("Year")
    ax.set_ylabel("Ratings (thousands)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.set_size_inches(2.95, 1.9)
    save(fig, "eda_time_activity", 2.95)

    # --- Figure: genre distribution ------------------------------------------
    fig, ax = plt.subplots()
    gc = genre_counts.sort_values()
    ax.barh(gc.index, gc.values, color=C_BLUE, height=0.68)
    ax.set_xlabel("Movies in catalog")
    ax.tick_params(axis="y", labelsize=6.3)
    fig.set_size_inches(2.95, 2.45)
    save(fig, "eda_genres", 2.95)

    print("saved EDA figures to", FIG)


if __name__ == "__main__":
    main()
