"""Evaluate Random and MostPop baselines on the shared validation/test candidates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.baselines import run_baselines  # noqa: E402
from seqrec.data import build_dataset  # noqa: E402


def main():
    ds = build_dataset()
    df = run_baselines(ds)
    cols = ["model", "split", "auc", "auc_global", "map@10", "ndcg@10", "hr@10"]
    print(df[cols].to_string(index=False))
    df.to_csv(config.RESULTS_DIR / "baseline_metrics.csv", index=False)


if __name__ == "__main__":
    main()
