"""Non-personalised baselines: Random and MostPop (train popularity)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import SequenceDataset
from .metrics import evaluate_candidates


def popularity_scores(dataset: SequenceDataset, cand: pd.DataFrame) -> np.ndarray:
    """Score each candidate item by its number of train interactions."""
    train = dataset.split_df[dataset.split_df["split"] == "train"]
    counts = train["item_idx"].value_counts()
    pop = np.zeros(dataset.n_items, dtype=np.float64)
    pop[counts.index.to_numpy()] = counts.to_numpy()
    return pop[cand["item_idx"].to_numpy()]


def random_scores(dataset: SequenceDataset, cand: pd.DataFrame, seed: int = config.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(len(cand))


def run_baselines(dataset: SequenceDataset) -> pd.DataFrame:
    rows = []
    for split in ("val", "test"):
        cand = dataset.candidates[dataset.candidates["split"] == split].reset_index(drop=True)
        for name, scores in (("Random", random_scores(dataset, cand)),
                             ("MostPop", popularity_scores(dataset, cand))):
            m = evaluate_candidates(cand, scores)
            m.update({"model": name, "split": split})
            rows.append(m)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ds = __import__("seqrec.data", fromlist=["build_dataset"]).build_dataset()
    df = run_baselines(ds)
    print(df[["model", "split", "auc", "map@10", "ndcg@10", "hr@10"]].to_string(index=False))
    df.to_csv(config.RESULTS_DIR / "baseline_metrics.csv", index=False)
