"""Full-catalogue ranking evaluation and a qualitative Top-10 case study.

The main protocol scores 100 candidates per user.  Here every model ranks all
9,724 items (seen train/validation items masked) to check how conclusions hold
under the more realistic full-catalogue setting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqrec import config  # noqa: E402
from seqrec.data import build_dataset, build_side_features  # noqa: E402
from seqrec.fusion import FUSION_REGISTRY  # noqa: E402
from seqrec.metrics import TOP_K  # noqa: E402
from seqrec.models import MLPRecommender  # noqa: E402
from seqrec.trainer import build_model, get_device, pad_sequence_batch  # noqa: E402


@torch.no_grad()
def scores_full(model, tag: str, ds, dev):
    """Return [n_users, n_items] score matrix for every model."""
    n_users, n_items = ds.n_users, ds.n_items
    if tag == "MLP":
        ue = model.user_emb.weight[:n_users]                       # [U, E]
        ie = model.item_emb.weight[:n_items]                       # [I, E]
        out = torch.zeros(n_users, n_items)
        for u in range(n_users):
            u_rep = ue[u].unsqueeze(0).expand(n_items, -1)
            x = torch.cat([u_rep, ie], dim=-1)
            out[u] = model.mlp(x).squeeze(-1).cpu()
        return out.numpy()

    # sequence / fusion models: encode each user on train+val history
    model.eval()
    seq_items, seq_ratings = [], []
    for u in range(n_users):
        it, rt = ds.sequence_for(u, "test", config.MAX_SEQ_LEN)
        seq_items.append(it)
        seq_ratings.append(rt)
    hs = []
    for start in range(0, n_users, 256):
        it, rt, ln = pad_sequence_batch(seq_items[start:start + 256], seq_ratings[start:start + 256],
                                        config.MAX_SEQ_LEN, model.pad_item, model.pad_rating, dev)
        hs.append(model.encode(it, rt, ln).cpu())
    h = torch.cat(hs)
    all_items = torch.arange(n_items, device=dev)
    if hasattr(model, "side_matrix"):
        reps = model.item_repr(all_items).cpu()
    else:
        reps = model.item_emb.weight[:n_items].detach().cpu()
    return (h @ reps.T).numpy()


def main():
    ds = build_dataset()
    side = build_side_features(ds)
    dev = get_device("auto")
    fused_kwargs = {"side_matrix": side["side_matrix"], "n_genres": len(side["genre_names"])}

    tags = ["MLP", "CNN1D", "LSTM", "SASRec", "FusionLSTM", "LSTM+GAN+FT"]
    rows = []
    fusion_scores = None
    for tag in tags:
        path = config.MODEL_DIR / f"{tag}.pt"
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        base = ckpt["model_name"]
        kwargs = fused_kwargs if base.startswith("Fusion") else {}
        model = build_model(base, ds, dev, **kwargs)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        scores = scores_full(model, base, ds, dev)

        # Mask every item already seen in train or validation.
        seen = np.zeros((ds.n_users, ds.n_items), dtype=bool)
        for u in range(ds.n_users):
            seen[u, ds.train_seq[u]] = True
            seen[u, int(ds.val_target[u])] = True
        scores_masked = scores.copy()
        scores_masked[seen] = -1e9
        target = ds.test_target
        tgt_score = scores_masked[np.arange(ds.n_users), target]
        # rank with deterministic tie-break by item index
        ranks = np.empty(ds.n_users, dtype=np.int64)
        item_idx = np.arange(ds.n_items)
        for u in range(ds.n_users):
            s = scores_masked[u]
            ranks[u] = int((s > tgt_score[u]).sum() + ((s == tgt_score[u]) & (item_idx < target[u])).sum() + 1)
        hr = float((ranks <= TOP_K).mean())
        ap = float(np.where(ranks <= TOP_K, 1.0 / ranks, 0.0).mean())
        ndcg = float(np.where(ranks <= TOP_K, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
        rows.append({"model": tag, "full_hr@10": round(hr, 4), "full_map@10": round(ap, 4),
                     "full_ndcg@10": round(ndcg, 4), "median_rank": int(np.median(ranks))})
        print(tag, rows[-1], flush=True)
        if tag == "FusionLSTM":
            fusion_scores = scores_masked

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "full_catalog_metrics.csv", index=False)

    # Case study: Top-10 list for user 1 (userId=1) from Fusion-LSTM over the full catalogue.
    if fusion_scores is not None:
        items = pd.read_csv(config.PROCESSED_DIR / "items.csv")
        raw = pd.read_csv(config.DATA_DIR / "ratings.csv")
        u = 0
        order = np.argsort(-fusion_scores[u], kind="stable")[:10]
        top = items.iloc[order][["movieId", "title", "genres"]].copy()
        top.insert(0, "rank", np.arange(1, 11))
        top["pred_score"] = np.round(fusion_scores[u][order], 3)
        top.to_csv(config.RESULTS_DIR / "case_study_user1_top10.csv", index=False)
        hist = raw[raw["userId"] == u + 1].sort_values("timestamp").tail(5)
        hist_titles = hist.merge(items[["movieId", "title", "genres"]], on="movieId", how="left")
        hist_titles.to_csv(config.RESULTS_DIR / "case_study_user1_history.csv", index=False)
        print("\nUser 1 history tail:")
        print(hist_titles[["title", "genres", "rating"]].to_string(index=False))
        print("\nUser 1 Fusion-LSTM Top-10 (full catalogue):")
        print(top[["rank", "title", "genres", "pred_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
