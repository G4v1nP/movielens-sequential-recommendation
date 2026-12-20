"""Train a sequential backbone with GAN-synthetic (and control) sequences.

Conditions compared on the exact same real validation/test candidates:
  1. real data only             (trained by scripts/run_models.py)
  2. real + GAN-synthetic       (tag "<BASE>+GAN")
  3. real + unigram-random      (tag "<BASE>+Rand", same sequence count)

Only the training set changes; validation early stopping and test metrics use
the untouched real users and candidates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset  # noqa: E402
from seqrec.gan import augment_dataset  # noqa: E402
from seqrec.trainer import train_sequence_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="LSTM")
    ap.add_argument("--mode", default="gan", choices=["gan", "control", "both"])
    # 1,000 synthetic sequences is the setting used for the reported runs.
    ap.add_argument("--n-synth", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    ds = build_dataset()
    arr = np.load(config.RESULTS_DIR / "gan_synth.npz")
    modes = ["gan", "control"] if args.mode == "both" else [args.mode]
    rows = []
    for mode in modes:
        if mode == "gan":
            items, levels = arr["items"], arr["levels"]
            tag = f"{args.base_model}+GAN"
        else:
            items, levels = arr["control_items"], arr["control_levels"]
            tag = f"{args.base_model}+Rand"
        items = items[: args.n_synth]
        levels = levels[: args.n_synth]
        aug = augment_dataset(ds, list(items), list(levels))
        print(f"[aug] {tag}: real samples {len(ds.sample_target)} -> {len(aug.sample_target)} "
              f"(+{len(aug.sample_target) - len(ds.sample_target)})", flush=True)
        s = train_sequence_model(args.base_model, aug, seed=args.seed, epochs=args.epochs,
                                 patience=args.patience, device=args.device, tag=tag)
        rows.append({"model": tag, "params": s["params"], "best_epoch": s["best_epoch"],
                     "val_auc": s["val"]["auc"], "val_ndcg@10": s["val"]["ndcg@10"],
                     "test_auc": s["test"]["auc"], "test_map@10": s["test"]["map@10"],
                     "test_ndcg@10": s["test"]["ndcg@10"], "test_hr@10": s["test"]["hr@10"],
                     "n_synth": len(items)})
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"gan_aug_{args.base_model}.csv", index=False)


if __name__ == "__main__":
    main()
