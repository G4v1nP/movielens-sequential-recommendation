"""Paired bootstrap for fusion and GAN-augmentation comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seqrec import config  # noqa: E402
from analyze_results import bootstrap_diff, load_per_user  # noqa: E402


def paired(a: str, b: str) -> dict:
    pa = load_per_user(a).sort_values("user_idx").reset_index(drop=True)
    pb = load_per_user(b).sort_values("user_idx").reset_index(drop=True)
    out = {}
    for col, name in (("auc", "auc"), ("map", "map@10"), ("ndcg", "ndcg@10"), ("hr", "hr@10")):
        out[name] = bootstrap_diff(pa[col].to_numpy(), pb[col].to_numpy())
    return out


def main():
    pairs = {
        "FusionLSTM_vs_LSTM": ("FusionLSTM", "LSTM"),
        "FusionSASRec_vs_SASRec": ("FusionSASRec", "SASRec"),
        "LSTM+GAN_vs_LSTM": ("LSTM+GAN", "LSTM"),
        "LSTM+Rand_vs_LSTM": ("LSTM+Rand", "LSTM"),
        "LSTM+GAN_vs_LSTM+Rand": ("LSTM+GAN", "LSTM+Rand"),
        "LSTM+GAN+FT_vs_LSTM": ("LSTM+GAN+FT", "LSTM"),
        "LSTM+Rand+FT_vs_LSTM": ("LSTM+Rand+FT", "LSTM"),
        "LSTM+GAN+FT_vs_LSTM+Rand+FT": ("LSTM+GAN+FT", "LSTM+Rand+FT"),
    }
    out = {}
    for name, (a, b) in pairs.items():
        if ((config.RESULTS_DIR / "per_user") / f"{a}_test.csv").exists() and ((config.RESULTS_DIR / "per_user") / f"{b}_test.csv").exists():
            out[name] = paired(a, b)
    with open(config.RESULTS_DIR / "bootstrap_extra.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
