"""Data loading, temporal leave-one-out split and candidate generation.

Protocol
--------
* Sort each user's ratings by ``timestamp`` (ties keep the original CSV row
  order, which is deterministic and reproducible).
* The last rating is the test target; the second-to-last is the validation
  target; everything earlier is training data.
* For both validation and test, every user receives one shared candidate list:
  the held-out positive plus 99 uniformly sampled negatives that the user never
  interacted with in train/validation/test.  All models are scored on exactly
  the same rows, so differences in AUC / MAP@10 / NDCG@10 are model effects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------

def _rating_level(rating: np.ndarray | pd.Series) -> np.ndarray:
    """Map ratings in {0.5, 1.0, ..., 5.0} to integer levels 0..9."""
    return np.rint(np.asarray(rating, dtype=np.float64) * 2.0 - 1.0).astype(np.int64)


def load_raw(data_dir: Path | str = config.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    ratings = pd.read_csv(data_dir / "ratings.csv")
    movies = pd.read_csv(data_dir / "movies.csv")
    tags = pd.read_csv(data_dir / "tags.csv")
    return ratings, movies, tags


def build_index_tables(ratings: pd.DataFrame, movies: pd.DataFrame):
    """Create contiguous 0-based indices for users and items.

    Returns
    -------
    item_ids : ndarray of raw MovieLens ids, ordered by the internal index
    genres : list of genre names
    movies_indexed : movies.csv restricted to rated movies, aligned to item_ids
    """
    item_ids = np.sort(ratings["movieId"].unique())
    item_to_idx = {mid: i for i, mid in enumerate(item_ids)}
    movies_indexed = movies.set_index("movieId").loc[item_ids].reset_index()
    movies_indexed.insert(1, "item_idx", np.arange(len(item_ids), dtype=np.int64))
    genre_sets = [str(g).split("|") for g in movies_indexed["genres"].fillna("")]
    genres = sorted({g for gs in genre_sets for g in gs})
    return item_ids, genres, movies_indexed, item_to_idx, genre_sets


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def build_split(seed: int = config.SEED) -> pd.DataFrame:
    """Return interaction-level frame with columns ``split`` and 0-based ids.

    Cached at ``data/processed/interactions.csv``.  The split itself does not
    depend on ``seed``; it is kept in the signature for API symmetry.
    """
    cache = config.PROCESSED_DIR / "interactions.csv"
    if cache.exists():
        return pd.read_csv(cache)

    ratings, movies, _ = load_raw()
    item_ids, genres, movies_indexed, item_to_idx, genre_sets = build_index_tables(ratings, movies)

    df = ratings.copy()
    df["order"] = np.arange(len(df), dtype=np.int64)
    df["user_idx"] = df["userId"].astype(np.int64) - 1
    df["item_idx"] = df["movieId"].map(item_to_idx).astype(np.int64)
    df["rating_level"] = _rating_level(df["rating"])

    # Stable sort: within the same timestamp the original CSV order is kept.
    df = df.sort_values(["user_idx", "timestamp", "order"], kind="mergesort").reset_index(drop=True)
    df["rank_from_end"] = df.groupby("user_idx").cumcount(ascending=False)
    df["split"] = np.where(df["rank_from_end"] == 0, "test",
                  np.where(df["rank_from_end"] == 1, "val", "train"))
    df = df.drop(columns=["rank_from_end"])
    df.to_csv(cache, index=False)

    # Persist auxiliary index tables for downstream scripts.
    pd.DataFrame({"item_idx": np.arange(len(item_ids)), "movieId": item_ids,
                  "title": movies_indexed["title"], "genres": movies_indexed["genres"]}
                 ).to_csv(config.PROCESSED_DIR / "items.csv", index=False)
    with open(config.PROCESSED_DIR / "genres.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(genres))
    return df


# ---------------------------------------------------------------------------
# Shared candidate lists
# ---------------------------------------------------------------------------

def build_candidates(split_df: pd.DataFrame, n_neg: int = config.N_NEG_EVAL,
                     seed: int = config.SEED) -> pd.DataFrame:
    """Build one fixed candidate list per user for validation and test.

    Each row: ``split, user_idx, item_idx, label`` (1 positive + ``n_neg``
    negatives).  Negatives exclude every item the user rated in train, val or
    test, so the positive can never be sampled as a negative.
    """
    cache = config.PROCESSED_DIR / f"candidates_{n_neg}.csv"
    if cache.exists():
        return pd.read_csv(cache)

    n_items = int(split_df["item_idx"].max()) + 1
    all_items = np.arange(n_items, dtype=np.int64)
    rng = np.random.default_rng(seed)

    train_items = split_df[split_df["split"] == "train"].groupby("user_idx")["item_idx"].apply(np.array)
    val_items = split_df[split_df["split"] == "val"].set_index("user_idx")["item_idx"]
    test_items = split_df[split_df["split"] == "test"].set_index("user_idx")["item_idx"]

    rows = []
    for user in range(int(split_df["user_idx"].max()) + 1):
        seen_train = train_items.get(user, np.array([], dtype=np.int64))
        v = int(val_items.loc[user])
        t = int(test_items.loc[user])
        # Candidate pool for validation excludes train, val positive and the
        # future test item; test pool excludes train, val, test.
        excl_val = np.concatenate([seen_train, [v, t]])
        excl_test = np.concatenate([seen_train, [v, t]])
        pool_val = np.setdiff1d(all_items, excl_val, assume_unique=False)
        pool_test = np.setdiff1d(all_items, excl_test, assume_unique=False)

        neg_val = rng.choice(pool_val, size=n_neg, replace=False)
        neg_test = rng.choice(pool_test, size=n_neg, replace=False)

        rows.append(pd.DataFrame({
            "split": "val", "user_idx": user,
            "item_idx": np.concatenate([[v], neg_val]),
            "label": np.concatenate([[1], np.zeros(n_neg, dtype=np.int64)]),
        }))
        rows.append(pd.DataFrame({
            "split": "test", "user_idx": user,
            "item_idx": np.concatenate([[t], neg_test]),
            "label": np.concatenate([[1], np.zeros(n_neg, dtype=np.int64)]),
        }))
    cand = pd.concat(rows, ignore_index=True)
    cand.to_csv(cache, index=False)
    return cand


# ---------------------------------------------------------------------------
# Sequence dataset container
# ---------------------------------------------------------------------------

@dataclass
class SequenceDataset:
    """In-memory tensors/lists shared by all models."""

    split_df: pd.DataFrame
    candidates: pd.DataFrame
    n_users: int
    n_items: int
    item_ids: np.ndarray
    genres: list[str]
    train_seq: list[np.ndarray]          # item indices, chronological
    train_rating: list[np.ndarray]       # rating levels 0..9
    val_target: np.ndarray               # item index
    val_target_rating: np.ndarray
    test_target: np.ndarray
    test_target_rating: np.ndarray
    unseen_train: list[np.ndarray]       # items not in the user's train history
    sample_user: np.ndarray              # training sample -> user
    sample_end: np.ndarray               # training sample -> prefix length (target index in train_seq)
    sample_target: np.ndarray            # training sample -> next item
    sample_rating: np.ndarray            # training sample -> rating level of next item

    def sequence_for(self, user: int, split: str, max_len: int = config.MAX_SEQ_LEN):
        """Chronological history before ``split`` target, truncated to last ``max_len``."""
        items = list(self.train_seq[user])
        ratings = list(self.train_rating[user])
        if split in ("val", "test"):
            # The validation target is part of the history when predicting test.
            if split == "test":
                items.append(int(self.val_target[user]))
                ratings.append(int(self.val_target_rating[user]))
        items = np.asarray(items[-max_len:], dtype=np.int64)
        ratings = np.asarray(ratings[-max_len:], dtype=np.int64)
        return items, ratings


def build_dataset(seed: int = config.SEED) -> SequenceDataset:
    split_df = build_split(seed=seed)
    candidates = build_candidates(split_df, seed=seed)
    ratings, movies, _ = load_raw()
    item_ids, genres, movies_indexed, item_to_idx, genre_sets = build_index_tables(ratings, movies)

    n_users = int(split_df["user_idx"].max()) + 1
    n_items = len(item_ids)

    train_df = split_df[split_df["split"] == "train"]
    val_df = split_df[split_df["split"] == "val"].sort_values("user_idx")
    test_df = split_df[split_df["split"] == "test"].sort_values("user_idx")

    train_seq, train_rating = [], []
    train_sets = []
    for user in range(n_users):
        sub = train_df[train_df["user_idx"] == user].sort_values(["timestamp", "order"], kind="mergesort")
        train_seq.append(sub["item_idx"].to_numpy(dtype=np.int64))
        train_rating.append(sub["rating_level"].to_numpy(dtype=np.int64))
        train_sets.append(set(sub["item_idx"].to_numpy(dtype=np.int64).tolist()))

    val_target = val_df["item_idx"].to_numpy(dtype=np.int64)
    val_target_rating = val_df["rating_level"].to_numpy(dtype=np.int64)
    test_target = test_df["item_idx"].to_numpy(dtype=np.int64)
    test_target_rating = test_df["rating_level"].to_numpy(dtype=np.int64)

    all_items = np.arange(n_items, dtype=np.int64)
    unseen_train = [np.setdiff1d(all_items, np.fromiter(train_sets[u], dtype=np.int64), assume_unique=False)
                    for u in range(n_users)]

    # Next-item training samples: for each user, target index t in [1, len(train)-1].
    su, se, st, sr = [], [], [], []
    for user in range(n_users):
        seq = train_seq[user]
        rt = train_rating[user]
        for t in range(1, len(seq)):
            su.append(user)
            se.append(t)
            st.append(int(seq[t]))
            sr.append(int(rt[t]))
    sample_user = np.asarray(su, dtype=np.int64)
    sample_end = np.asarray(se, dtype=np.int64)
    sample_target = np.asarray(st, dtype=np.int64)
    sample_rating = np.asarray(sr, dtype=np.int64)

    return SequenceDataset(
        split_df=split_df, candidates=candidates, n_users=n_users, n_items=n_items,
        item_ids=item_ids, genres=genres,
        train_seq=train_seq, train_rating=train_rating,
        val_target=val_target, val_target_rating=val_target_rating,
        test_target=test_target, test_target_rating=test_target_rating,
        unseen_train=unseen_train,
        sample_user=sample_user, sample_end=sample_end,
        sample_target=sample_target, sample_rating=sample_rating,
    )


def parse_year(title: str) -> int:
    m = re.search(r"\((\d{4})\)\s*$", str(title))
    return int(m.group(1)) if m else 0


def build_side_features(dataset: SequenceDataset, seed: int = config.SEED) -> dict:
    """Item-side features from train statistics only (no validation/test leakage).

    Returns dict with:
      genre_matrix (n_items, n_genres) float32
      year (n_items,) normalized to [0,1]
      count, mean_rating, std_rating from train only
      side_matrix (n_items, D) concatenation used by the fusion model
      user_genre_pref (n_users, n_genres) rating-weighted genre profile
    """
    ratings, movies, _ = load_raw()
    item_ids, genres, movies_indexed, item_to_idx, genre_sets = build_index_tables(ratings, movies)
    n_items = len(item_ids)
    n_genres = len(genres)

    genre_matrix = np.zeros((n_items, n_genres), dtype=np.float32)
    genre_idx = {g: i for i, g in enumerate(genres)}
    for i, gs in enumerate(genre_sets):
        for g in gs:
            genre_matrix[i, genre_idx[g]] = 1.0

    year = np.array([parse_year(t) for t in movies_indexed["title"]], dtype=np.float32)
    valid = year > 0
    year_norm = np.zeros_like(year)
    if valid.any():
        y0, y1 = year[valid].min(), year[valid].max()
        year_norm[valid] = (year[valid] - y0) / max(y1 - y0, 1.0)

    train_df = dataset.split_df[dataset.split_df["split"] == "train"]
    agg = train_df.groupby("item_idx")["rating"].agg(["count", "mean", "std"])
    count = np.zeros(n_items, dtype=np.float32)
    mean_r = np.zeros(n_items, dtype=np.float32)
    std_r = np.zeros(n_items, dtype=np.float32)
    count[agg.index.to_numpy()] = agg["count"].to_numpy(dtype=np.float32)
    mean_r[agg.index.to_numpy()] = agg["mean"].to_numpy(dtype=np.float32)
    std_r[agg.index.to_numpy()] = agg["std"].fillna(0.0).to_numpy(dtype=np.float32)

    side_matrix = np.concatenate([
        genre_matrix,
        np.log1p(count)[:, None] / np.log1p(count.max()),
        (mean_r / 5.0)[:, None],
        (std_r / 2.0)[:, None],
        year_norm[:, None],
    ], axis=1).astype(np.float32)

    # User genre profile: rating-centred weights (rating - 2.5) over train items.
    user_genre = np.zeros((dataset.n_users, n_genres), dtype=np.float32)
    for u in range(dataset.n_users):
        items = dataset.train_seq[u]
        r = dataset.train_rating[u].astype(np.float32) * 0.5 + 0.5
        w = (r - 2.5) / 2.5
        if len(items):
            user_genre[u] = (genre_matrix[items] * w[:, None]).sum(0) / max(len(items), 1)

    return {
        "genre_names": genres,
        "genre_matrix": genre_matrix,
        "year_norm": year_norm,
        "item_count": count,
        "item_mean_rating": mean_r,
        "item_std_rating": std_r,
        "side_matrix": side_matrix,
        "user_genre_pref": user_genre,
    }
