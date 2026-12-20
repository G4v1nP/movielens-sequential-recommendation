"""Train and evaluate the four core models on the shared protocol.

Usage:
    PYTHONPATH=src python scripts/run_models.py --models MLP,CNN1D,LSTM,SASRec
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, build_side_features  # noqa: E402
from seqrec.trainer import train_mlp, train_sequence_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="MLP,CNN1D,LSTM,SASRec")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-len", type=int, default=config.MAX_SEQ_LEN)
    args = ap.parse_args()

    ds = build_dataset(seed=config.SEED)
    summaries = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        tag = f"{name}{args.tag}"
        if name == "MLP":
            s = train_mlp(ds, seed=args.seed, epochs=args.epochs, patience=args.patience,
                          device=args.device, tag=tag)
        else:
            kwargs = {}
            if name.startswith("Fusion"):
                side = build_side_features(ds)
                kwargs = {"side_matrix": side["side_matrix"],
                          "n_genres": len(side["genre_names"])}
            s = train_sequence_model(name, ds, seed=args.seed, epochs=args.epochs,
                                     patience=args.patience, device=args.device,
                                     tag=tag, max_len=args.max_len, model_kwargs=kwargs)
        summaries.append({
            "model": s["model"], "params": s["params"], "best_epoch": s["best_epoch"],
            "val_auc": s["val"]["auc"], "val_map@10": s["val"]["map@10"], "val_ndcg@10": s["val"]["ndcg@10"],
            "test_auc": s["test"]["auc"], "test_auc_global": s["test"]["auc_global"],
            "test_map@10": s["test"]["map@10"], "test_ndcg@10": s["test"]["ndcg@10"],
            "test_hr@10": s["test"]["hr@10"], "elapsed_s": s["elapsed_s"],
        })
    df = pd.DataFrame(summaries)
    out = config.RESULTS_DIR / "model_comparison.csv"
    if out.exists():
        old = pd.read_csv(out)
        old = old[~old["model"].isin(df["model"])]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
