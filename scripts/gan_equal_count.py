"""Equal-count checks behind the GAN diagnostics paragraph.

Item coverage grows with the number of sequences, so the 2,000 synthetic
sequences are compared with the 610 real user histories on an equal-count
basis: the first 610 synthetic sequences against the 610 real tail windows
(last up to 20 training ratings of every user).

Outputs
-------
results/gan_equal_count.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, build_side_features  # noqa: E402

N_EQUAL = 610


def main() -> None:
    ds = build_dataset()
    side = build_side_features(ds)
    count = side["item_count"]
    seen = int((count > 0).sum())

    z = np.load(config.RESULTS_DIR / "gan_synth.npz")
    items, levels = z["items"], z["levels"]

    real_items = np.concatenate([ds.train_seq[u][-20:] for u in range(ds.n_users)])
    real_levels = np.concatenate([ds.train_rating[u][-20:] for u in range(ds.n_users)])
    train = ds.split_df[ds.split_df["split"] == "train"]["rating"].to_numpy()

    out = {
        "n_synth_used": N_EQUAL,
        "n_real_users": int(ds.n_users),
        "synth610_coverage": float(len(np.unique(items[:N_EQUAL])) / seen),
        "real610_coverage": float(len(np.unique(real_items)) / seen),
        "synth_mean_rating": float((levels.ravel() * 0.5 + 0.5).mean()),
        "real_tail_mean_rating": float((real_levels * 0.5 + 0.5).mean()),
        "train_mean_rating": float(train.mean()),
    }
    path = config.RESULTS_DIR / "gan_equal_count.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
