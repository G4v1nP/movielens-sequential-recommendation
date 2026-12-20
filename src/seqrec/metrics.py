"""Evaluation metrics: AUC, MAP@10 and NDCG@10 under a shared candidate protocol."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TOP_K = 10


def _sort_scores(items: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return items ordered by descending score; ties broken by smaller item id."""
    # Lexsort uses the last key as primary: (-score, item_idx)
    order = np.lexsort((items, -scores))
    return items[order]


def per_user_auc(y_true: np.ndarray, y_score: np.ndarray, user_idx: np.ndarray) -> dict[int, float]:
    """Per-user ROC-AUC on the candidate list."""
    out: dict[int, float] = {}
    for u in np.unique(user_idx):
        mask = user_idx == u
        yt = y_true[mask]
        if yt.min() == yt.max():
            continue
        out[int(u)] = float(roc_auc_score(yt, y_score[mask]))
    return out


def ranking_per_user(cand: pd.DataFrame, scores: np.ndarray, k: int = TOP_K) -> dict[int, dict[str, float]]:
    """Per-user HR@k, MAP@k and NDCG@k with binary relevance.

    ``cand`` must contain ``user_idx, item_idx, label`` and ``scores`` must be
    aligned row-wise with ``cand``.
    """
    frame = cand[["user_idx", "item_idx", "label"]].copy()
    frame["score"] = scores
    out: dict[int, dict[str, float]] = {}
    for u, g in frame.groupby("user_idx", sort=True):
        items = g["item_idx"].to_numpy()
        rel = g["label"].to_numpy().astype(np.int64)
        sc = g["score"].to_numpy(dtype=np.float64)
        ranked = _sort_scores(items, sc)
        rel_map = dict(zip(items, rel))
        top = [rel_map[i] for i in ranked[:k]]
        hits = np.asarray(top, dtype=np.float64)

        # AP@k: mean of precision at relevant positions.
        n_rel = int(rel.sum())
        if n_rel == 0:
            out[int(u)] = {"hr": 0.0, "map": 0.0, "ndcg": 0.0}
            continue
        precisions = np.cumsum(hits) / (np.arange(k) + 1.0)
        ap = float((precisions * hits).sum() / min(n_rel, k))
        dcg = float(((2 ** hits - 1) / np.log2(np.arange(2, k + 2))).sum())
        ideal = np.sort(rel)[::-1][:k].astype(np.float64)
        idcg = float(((2 ** ideal - 1) / np.log2(np.arange(2, k + 2))).sum())
        ndcg = dcg / idcg if idcg > 0 else 0.0
        hr = float(hits.sum() > 0)
        out[int(u)] = {"hr": hr, "map": ap, "ndcg": ndcg}
    return out


def evaluate_candidates(cand: pd.DataFrame, scores: np.ndarray,
                        require_full: bool = True) -> dict[str, float]:
    """Aggregate metrics for one split.

    Returns macro-averaged AUC, MAP@10, NDCG@10, HR@10, plus global AUC over
    all candidate rows and the number of users evaluated.
    """
    y_true = cand["label"].to_numpy()
    users = cand["user_idx"].to_numpy()
    scores = np.asarray(scores, dtype=np.float64)
    if require_full:
        per_counts = cand.groupby("user_idx").size()
        assert per_counts.nunique() == 1, "candidate list sizes differ across users"

    aucs = per_user_auc(y_true, scores, users)
    ranks = ranking_per_user(cand, scores)
    metrics = {
        "auc": float(np.mean(list(aucs.values()))),
        "auc_std": float(np.std(list(aucs.values()))),
        "auc_global": float(roc_auc_score(y_true, scores)),
        "map@10": float(np.mean([v["map"] for v in ranks.values()])),
        "ndcg@10": float(np.mean([v["ndcg"] for v in ranks.values()])),
        "hr@10": float(np.mean([v["hr"] for v in ranks.values()])),
        "n_users": len(ranks),
        "n_rows": len(cand),
    }
    return metrics


def metrics_from_scores(cand: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    return evaluate_candidates(cand, scores)
