"""Fine-tune an augmented-model checkpoint on real data only (two-stage training)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset  # noqa: E402
from seqrec.trainer import train_sequence_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="LSTM")
    ap.add_argument("--init", default="LSTM+GAN")
    ap.add_argument("--tag", default="LSTM+GAN+FT")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    ds = build_dataset()
    s = train_sequence_model(args.base_model, ds, epochs=args.epochs, patience=args.epochs,
                             lr=args.lr, device=args.device, tag=args.tag, init_checkpoint=args.init)
    print(s["test"])


if __name__ == "__main__":
    main()
