"""Aggregate metrics, slice analysis and paired bootstrap comparisons.

Outputs
-------
results/analysis_summary.csv   main comparison table (val & test)
results/slice_metrics.csv      test metrics by test-item popularity bucket
results/bootstrap.json         paired bootstrap over users vs reference model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, build_side_features  # noqa: E402


def load_per_user(model: str, split: str = "test") -> pd.DataFrame:
    p = config.RESULTS_DIR / "per_user" / f"{model}_{split}.csv"
    return pd.read_csv(p)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired bootstrap of mean(a) - mean(b) over users."""
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    obs = float(d.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": round(obs, 5), "ci_low": round(float(lo), 5),
            "ci_high": round(float(hi), 5), "p_value": round(float(min(p, 1.0)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--reference", default="MLP")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ds = build_dataset()
    side = build_side_features(ds)
    test_target = ds.test_target
    train_count = side["item_count"][test_target]

    # Test-item popularity buckets for every user.
    buckets = np.full(ds.n_users, "20+", dtype=object)
    buckets[train_count <= 19] = "5-19"
    buckets[train_count <= 4] = "1-4"
    buckets[train_count == 0] = "0"
    val_t = ds.split_df[ds.split_df["split"] == "val"].sort_values("user_idx")["timestamp"].to_numpy()
    test_t = ds.split_df[ds.split_df["split"] == "test"].sort_values("user_idx")["timestamp"].to_numpy()
    tied = val_t == test_t

    metric_files = sorted(config.RESULTS_DIR.glob("metrics_*.json"))
    models = [json.loads(p.read_text())["model"] for p in metric_files]
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.tag:
        models = [m for m in models if m.endswith(args.tag) or m == args.reference]

    rows, slice_rows, boot = [], [], {}
    per_user_metrics = {}
    for m in models:
        path = config.RESULTS_DIR / f"metrics_{m}.json"
        if not path.exists():
            print("missing", path)
            continue
        s = json.loads(path.read_text())
        rows.append({
            "model": m, "base": s.get("base_model", m), "params": s["params"],
            "best_epoch": s["best_epoch"], "elapsed_s": s["elapsed_s"],
            "val_auc": round(s["val"]["auc"], 4), "val_map@10": round(s["val"]["map@10"], 4),
            "val_ndcg@10": round(s["val"]["ndcg@10"], 4),
            "test_auc": round(s["test"]["auc"], 4), "test_auc_global": round(s["test"]["auc_global"], 4),
            "test_map@10": round(s["test"]["map@10"], 4), "test_ndcg@10": round(s["test"]["ndcg@10"], 4),
            "test_hr@10": round(s["test"]["hr@10"], 4),
        })
        pu = load_per_user(m)
        per_user_metrics[m] = pu
        meta = pd.DataFrame({"user_idx": np.arange(ds.n_users), "bucket": buckets, "tied": tied})
        dfp = meta.merge(pu, on="user_idx", how="inner")
        # Keep six decimals so that downstream tables never double-round.
        for b in ["0", "1-4", "5-19", "20+", "all"]:
            sub = dfp if b == "all" else dfp[dfp["bucket"] == b]
            slice_rows.append({"model": m, "bucket": b, "n_users": len(sub),
                               "auc": round(sub["auc"].mean(), 6),
                               "map@10": round(sub["map"].mean(), 6),
                               "ndcg@10": round(sub["ndcg"].mean(), 6)})
        # tied vs non-tied split
        for flag in (True, False):
            sub = dfp[dfp["tied"] == flag]
            slice_rows.append({"model": m, "bucket": "tied" if flag else "untied", "n_users": len(sub),
                               "auc": round(sub["auc"].mean(), 6),
                               "map@10": round(sub["map"].mean(), 6),
                               "ndcg@10": round(sub["ndcg"].mean(), 6)})

    summary = pd.DataFrame(rows).sort_values("test_ndcg@10", ascending=False)
    summary.to_csv(config.RESULTS_DIR / "analysis_summary.csv", index=False)
    pd.DataFrame(slice_rows).to_csv(config.RESULTS_DIR / "slice_metrics.csv", index=False)
    print(summary.to_string(index=False))

    # Paired bootstrap versus reference model
    if args.reference in per_user_metrics:
        ref = per_user_metrics[args.reference].sort_values("user_idx").reset_index(drop=True)
        for m, pu in per_user_metrics.items():
            if m == args.reference:
                continue
            cur = pu.sort_values("user_idx").reset_index(drop=True)
            boot[m] = {}
            for col, name in (("auc", "auc"), ("map", "map@10"), ("ndcg", "ndcg@10")):
                boot[m][name] = bootstrap_diff(cur[col].to_numpy(), ref[col].to_numpy())
        with open(config.RESULTS_DIR / "bootstrap.json", "w", encoding="utf-8") as f:
            json.dump(boot, f, indent=2)
        print(json.dumps(boot, indent=2))


if __name__ == "__main__":
    main()
