"""Train the sequence GAN, decode synthetic rating sequences and report diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, build_side_features  # noqa: E402
from seqrec.gan import (LENGTH, decode_tokens, diagnostics, fit_token_space,  # noqa: E402
                        generate_tokens, train_gan, unigram_tokens)

C_BLUE = "#3B6FB6"
C_ORANGE = "#D9822B"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def plot_outputs(log: pd.DataFrame, diag: dict, genre_names: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 1.85))
    axes[0].plot(log["step"], log["d_loss"], color=C_BLUE, lw=1.1, label="D loss")
    axes[0].plot(log["step"], log["g_loss"], color=C_ORANGE, lw=1.1, label="G loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_title("(a) Training losses", loc="left")
    axes[0].axhline(0, color="#999999", lw=0.5, ls=":")

    axes[1].plot(log["step"], log["d_real"], color=C_BLUE, lw=1.1, label="D(real)")
    axes[1].plot(log["step"], log["d_fake"], color=C_ORANGE, lw=1.1, label="D(synth)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("D probability (real)")
    axes[1].legend(frameon=False, loc="best")
    axes[1].set_title("(b) Real vs synthetic scores", loc="left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(config.FIG_DIR / "gan_training.png")
    fig.savefig(config.FIG_DIR / "gan_training.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(5.9, 1.95))
    levels = np.arange(0.5, 5.01, 0.5)
    x = np.arange(len(levels))
    w = 0.38
    axes[0].bar(x - w / 2, diag["rating_real"], w, color=C_BLUE, label="Real")
    axes[0].bar(x + w / 2, diag["rating_synth"], w, color=C_ORANGE, label="Synthetic")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{v:g}" for v in levels], fontsize=6.5)
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Share")
    axes[0].legend(frameon=False)
    axes[0].set_title("(a) Rating distribution", loc="left")

    order = np.argsort(diag["genre_real"])[::-1][:10]
    names = [genre_names[i] for i in order]
    y = np.arange(len(order))
    axes[1].barh(y - w / 2, np.array(diag["genre_real"])[order], w, color=C_BLUE, label="Real")
    axes[1].barh(y + w / 2, np.array(diag["genre_synth"])[order], w, color=C_ORANGE, label="Synthetic")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names, fontsize=6.3)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Share of genre tags")
    axes[1].set_title("(b) Genre profile", loc="left")
    axes[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(config.FIG_DIR / "gan_distributions.png")
    fig.savefig(config.FIG_DIR / "gan_distributions.svg")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--n-synth", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--emb-std", type=float, default=0.2)
    ap.add_argument("--tag", default="gan")
    args = ap.parse_args()

    t0 = time.time()
    ds = build_dataset()
    side = build_side_features(ds)
    t0 = time.time()
    tok = fit_token_space(ds, side, n_clusters=args.clusters, seed=args.seed)
    print(f"token space: {args.clusters} clusters, vocab {tok.vocab}, "
          f"cluster sizes min/median/max {tok.cluster_sizes.min()}/{int(np.median(tok.cluster_sizes))}/{tok.cluster_sizes.max()} "
          f"({time.time()-t0:.1f}s)", flush=True)

    out = train_gan(ds, tok, steps=args.steps, batch_size=args.batch_size, d_steps=args.d_steps,
                    lr=args.lr, emb_std=args.emb_std, seed=args.seed,
                    device=args.device, tag=args.tag)
    G = out["G"]
    dev = next(G.parameters()).device
    tokens = generate_tokens(G, args.n_synth, G.latent_dim, dev, seed=args.seed, tau=0.8)
    items, levels = decode_tokens(tokens, tok, side["item_count"], seed=args.seed)
    ctrl_tokens = unigram_tokens(ds, tok, args.n_synth, LENGTH, seed=args.seed)
    ctrl_items, ctrl_levels = decode_tokens(ctrl_tokens, tok, side["item_count"], seed=args.seed + 1)

    # Real windows of length 20 (one tail window per user) for diagnostics.
    real_items, real_levels = [], []
    for u in range(ds.n_users):
        it = ds.train_seq[u][-LENGTH:]
        rt = ds.train_rating[u][-LENGTH:]
        if len(it) < LENGTH:
            it = np.concatenate([np.full(LENGTH - len(it), -1), it])
            rt = np.concatenate([np.zeros(LENGTH - len(rt), dtype=int), rt])
        real_items.append(it)
        real_levels.append(rt)
    real_items = np.stack(real_items)
    real_levels = np.stack(real_levels)
    # Diagnostics use real rows where all items are valid.
    valid = (real_items >= 0).all(axis=1)
    diag = diagnostics(real_items[valid], real_levels[valid], items, levels, side)
    diag["n_clusters"] = args.clusters
    diag["vocab"] = int(tok.vocab)
    diag["gan_steps"] = args.steps
    diag["n_synth_requested"] = args.n_synth
    diag["elapsed_s"] = round(time.time() - t0, 1)
    diag["cluster_sizes_min_median_max"] = [int(tok.cluster_sizes.min()),
                                            int(np.median(tok.cluster_sizes)),
                                            int(tok.cluster_sizes.max())]

    np.savez_compressed(
        config.RESULTS_DIR / "gan_synth.npz",
        tokens=tokens.astype(np.int16), items=items.astype(np.int32),
        levels=levels.astype(np.int8), control_tokens=ctrl_tokens.astype(np.int16),
        control_items=ctrl_items.astype(np.int32), control_levels=ctrl_levels.astype(np.int8),
        item_cluster=tok.item_cluster.astype(np.int16),
    )
    with open(config.RESULTS_DIR / "gan_summary.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(json.dumps({k: v for k, v in diag.items() if not isinstance(v, list)}, indent=2))

    log = pd.DataFrame(out["log"])
    plot_outputs(log, diag, side["genre_names"])
    print("saved GAN artifacts to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
