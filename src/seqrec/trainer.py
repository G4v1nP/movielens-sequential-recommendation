"""Training and evaluation loops shared by all models.

Every model sees the same split, candidate lists, negative-sampling pool and
early-stopping criterion (validation NDCG@10).  Test metrics are computed once
from the best validation checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config
from .data import SequenceDataset
from .metrics import evaluate_candidates, per_user_auc, ranking_per_user
from .models import (CNN1DRecommender, LSTMRecommender, MLPRecommender,
                     SASRecRecommender, count_parameters)

SCORES_DIR = config.RESULTS_DIR / "scores"
PER_USER_DIR = config.RESULTS_DIR / "per_user"
SCORES_DIR.mkdir(parents=True, exist_ok=True)
PER_USER_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    pref = preferred or os.environ.get("SEQREC_DEVICE", "auto")
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Padded batch helpers
# ---------------------------------------------------------------------------

def pad_sequence_batch(seq_items: list[np.ndarray], seq_ratings: list[np.ndarray],
                       max_len: int, pad_item: int, pad_rating: int, device: torch.device):
    lengths = np.array([len(s) for s in seq_items], dtype=np.int64)
    lengths = np.clip(lengths, 1, max_len)
    bsz = len(seq_items)
    L = int(max(len(s) for s in seq_items))
    items = np.full((bsz, L), pad_item, dtype=np.int64)
    ratings = np.full((bsz, L), pad_rating, dtype=np.int64)
    for i, (it, rt) in enumerate(zip(seq_items, seq_ratings)):
        n = min(len(it), max_len)
        items[i, :n] = it[-n:]
        ratings[i, :n] = rt[-n:]
    return (torch.from_numpy(items).to(device),
            torch.from_numpy(ratings).to(device),
            torch.from_numpy(lengths).to(device))


class NextItemDataset(Dataset):
    """Returns (truncated history items, ratings, target item, user id)."""

    def __init__(self, dataset: SequenceDataset, max_len: int):
        self.ds = dataset
        self.max_len = max_len
        self.users = dataset.sample_user
        self.ends = dataset.sample_end
        self.targets = dataset.sample_target

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        u = int(self.users[idx])
        end = int(self.ends[idx])
        items = self.ds.train_seq[u][:end][-self.max_len:]
        ratings = self.ds.train_rating[u][:end][-self.max_len:]
        return items, ratings, int(self.targets[idx]), u


def collate_next_item(batch, pad_item: int, pad_rating: int):
    seq_items = [b[0] for b in batch]
    seq_ratings = [b[1] for b in batch]
    targets = np.array([b[2] for b in batch], dtype=np.int64)
    users = np.array([b[3] for b in batch], dtype=np.int64)
    L = int(max(len(s) for s in seq_items))
    bsz = len(batch)
    items = np.full((bsz, L), pad_item, dtype=np.int64)
    ratings = np.full((bsz, L), pad_rating, dtype=np.int64)
    lengths = np.zeros(bsz, dtype=np.int64)
    for i, (it, rt) in enumerate(zip(seq_items, seq_ratings)):
        n = len(it)
        items[i, :n] = it
        ratings[i, :n] = rt
        lengths[i] = max(n, 1)
    return (torch.from_numpy(items), torch.from_numpy(ratings),
            torch.from_numpy(lengths), torch.from_numpy(targets), torch.from_numpy(users))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_users(model, dataset: SequenceDataset, split: str, device: torch.device,
                 max_len: int = config.MAX_SEQ_LEN, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    seq_items, seq_ratings = [], []
    for u in range(dataset.n_users):
        it, rt = dataset.sequence_for(u, split, max_len)
        seq_items.append(it)
        seq_ratings.append(rt)
    outs = []
    for start in range(0, dataset.n_users, batch_size):
        it_b, rt_b = seq_items[start:start + batch_size], seq_ratings[start:start + batch_size]
        items_t, ratings_t, lengths_t = pad_sequence_batch(
            it_b, rt_b, max_len, model.pad_item, model.pad_rating, device)
        h = model.encode(items_t, ratings_t, lengths_t)
        outs.append(h.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def score_candidates_seq(model, dataset: SequenceDataset, split: str, device: torch.device,
                         max_len: int = config.MAX_SEQ_LEN) -> np.ndarray:
    cand = dataset.candidates[dataset.candidates["split"] == split].reset_index(drop=True)
    h = encode_users(model, dataset, split, device, max_len)
    # torch.tensor copies the pandas buffers; from_numpy would warn on read-only arrays.
    users = torch.tensor(cand["user_idx"].to_numpy(dtype=np.int64))
    items = torch.tensor(cand["item_idx"].to_numpy(dtype=np.int64))
    scores = []
    for start in range(0, len(cand), 8192):
        u = users[start:start + 8192].to(device)
        it = items[start:start + 8192].to(device)
        scores.append(model.score_candidates(h.to(device)[u], it).cpu())
    return torch.cat(scores).numpy()


@torch.no_grad()
def score_candidates_mlp(model: MLPRecommender, dataset: SequenceDataset, split: str,
                         device: torch.device) -> np.ndarray:
    # Eval mode matters: the MLP has dropout, and scoring must be deterministic.
    model.eval()
    cand = dataset.candidates[dataset.candidates["split"] == split].reset_index(drop=True)
    # torch.tensor copies the pandas buffers; from_numpy would warn on read-only arrays.
    users = torch.tensor(cand["user_idx"].to_numpy(dtype=np.int64))
    items = torch.tensor(cand["item_idx"].to_numpy(dtype=np.int64))
    scores = []
    for start in range(0, len(cand), 8192):
        u = users[start:start + 8192].to(device)
        it = items[start:start + 8192].to(device)
        scores.append(model(u, it).cpu())
    return torch.cat(scores).numpy()


def evaluate_split(model, model_name: str, dataset: SequenceDataset, split: str,
                   device: torch.device, max_len: int = config.MAX_SEQ_LEN) -> dict:
    if model_name == "MLP":
        scores = score_candidates_mlp(model, dataset, split, device)
    else:
        scores = score_candidates_seq(model, dataset, split, device, max_len)
    cand = dataset.candidates[dataset.candidates["split"] == split].reset_index(drop=True)
    metrics = evaluate_candidates(cand, scores)
    return metrics, scores, cand


def save_per_user(model_name: str, split: str, cand: pd.DataFrame, scores: np.ndarray):
    frame = cand[["user_idx", "item_idx", "label"]].copy()
    frame["score"] = scores
    ranks = ranking_per_user(cand, scores)
    aucs = per_user_auc(cand["label"].to_numpy(), scores, cand["user_idx"].to_numpy())
    rows = []
    for u, r in ranks.items():
        rows.append({"user_idx": u, "auc": aucs.get(u, np.nan), **r})
    pd.DataFrame(rows).to_csv(PER_USER_DIR / f"{model_name}_{split}.csv", index=False)
    np.save(SCORES_DIR / f"{model_name}_{split}.npy", scores.astype(np.float32))


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(model_name: str, dataset: SequenceDataset, device: torch.device,
                **kwargs) -> nn.Module:
    if model_name == "MLP":
        model = MLPRecommender(dataset.n_users, dataset.n_items, **kwargs)
    elif model_name == "CNN1D":
        model = CNN1DRecommender(dataset.n_items, **kwargs)
    elif model_name == "LSTM":
        model = LSTMRecommender(dataset.n_items, **kwargs)
    elif model_name == "SASRec":
        model = SASRecRecommender(dataset.n_items, **kwargs)
    elif model_name.startswith("Fusion"):
        from .fusion import FUSION_REGISTRY
        model = FUSION_REGISTRY[model_name](dataset.n_items, **kwargs)
    else:
        raise ValueError(f"unknown model {model_name}")
    return model.to(device)


# ---------------------------------------------------------------------------
# Sequence-model training
# ---------------------------------------------------------------------------

def sample_negatives(users: np.ndarray, dataset: SequenceDataset, k: int,
                     rng: np.random.Generator) -> np.ndarray:
    neg = np.empty((len(users), k), dtype=np.int64)
    for j, u in enumerate(users):
        pool = dataset.unseen_train[int(u)]
        neg[j] = pool[rng.integers(0, len(pool), size=k)]
    return neg


def train_sequence_model(model_name: str, dataset: SequenceDataset,
                         seed: int = config.SEED, epochs: int = 30, patience: int = 5,
                         batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-5,
                         n_neg: int = config.N_NEG_TRAIN, max_len: int = config.MAX_SEQ_LEN,
                         device: str | None = None, model_kwargs: dict | None = None,
                         tag: str | None = None, verbose: bool = True,
                         init_checkpoint: str | None = None) -> dict:
    """Train a sequence model with early stopping on validation NDCG@10.

    ``init_checkpoint`` optionally warm-starts the weights from a saved tag,
    which is used for the GAN-pretrained / real-fine-tuned experiment.
    """
    tag = tag or model_name
    set_seed(seed)
    dev = get_device(device)
    model = build_model(model_name, dataset, dev, **(model_kwargs or {}))
    if init_checkpoint is not None:
        ckpt = torch.load(config.MODEL_DIR / f"{init_checkpoint}.pt", map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        if verbose:
            print(f"[{tag}] initialised from {init_checkpoint}", flush=True)
    n_params = count_parameters(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    ds = NextItemDataset(dataset, max_len)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0,
        collate_fn=lambda b: collate_next_item(b, model.pad_item, model.pad_rating),
        drop_last=False,
    )

    val_cand = dataset.candidates[dataset.candidates["split"] == "val"].reset_index(drop=True)
    best_score, best_epoch, bad = -1.0, 0, 0
    best_state = None
    log_rows = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, total_n = 0.0, 0
        for items, ratings, lengths, targets, users in loader:
            items, ratings, lengths = items.to(dev), ratings.to(dev), lengths.to(dev)
            targets, users = targets.to(dev), users.to(dev)
            neg_np = sample_negatives(users.cpu().numpy(), dataset, n_neg, rng)
            neg = torch.from_numpy(neg_np).to(dev)
            pos_logits, neg_logits = model(items, ratings, lengths, targets, neg)
            logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
            labels = torch.zeros_like(logits)
            labels[:, 0] = 1.0
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.item()) * len(targets)
            total_n += len(targets)
        train_loss = total_loss / max(total_n, 1)

        # Validation (best checkpoint selection)
        if model_name == "MLP":
            val_scores = score_candidates_mlp(model, dataset, "val", dev)
        else:
            val_scores = score_candidates_seq(model, dataset, "val", dev, max_len)
        val_m = evaluate_candidates(val_cand, val_scores)
        dt = time.time() - t0
        model.zero_grad(set_to_none=True)
        if dev.type == "mps":
            torch.mps.empty_cache()

        log_rows.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                         "val_auc": round(val_m["auc"], 5), "val_map@10": round(val_m["map@10"], 5),
                         "val_ndcg@10": round(val_m["ndcg@10"], 5), "val_hr@10": round(val_m["hr@10"], 5),
                         "epoch_time_s": round(dt, 2)})
        if verbose:
            print(f"[{tag}] epoch {epoch:02d} loss {train_loss:.4f} val_auc {val_m['auc']:.4f} "
                  f"val_ndcg {val_m['ndcg@10']:.4f} ({dt:.1f}s)", flush=True)

        # NDCG@10 is the primary model-selection metric.
        if val_m["ndcg@10"] > best_score + 1e-4:
            best_score, best_epoch, bad = val_m["ndcg@10"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"[{tag}] early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    pd.DataFrame(log_rows).to_csv(config.LOG_DIR / f"{tag}.csv", index=False)

    metrics_out = {}
    for split in ("val", "test"):
        m, scores, cand = evaluate_split(model, model_name, dataset, split, dev, max_len)
        save_per_user(tag, split, cand, scores)
        metrics_out[split] = m

    torch.save({"state_dict": best_state, "model_name": model_name, "model_kwargs": model_kwargs or {},
                "n_items": dataset.n_items, "n_users": dataset.n_users, "max_len": max_len},
               config.MODEL_DIR / f"{tag}.pt")
    elapsed = time.time() - t_start
    summary = {"model": tag, "base_model": model_name, "seed": seed, "params": n_params,
               "best_epoch": best_epoch, "epochs_run": len(log_rows), "elapsed_s": round(elapsed, 1),
               "val": metrics_out["val"], "test": metrics_out["test"]}
    with open(config.RESULTS_DIR / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"[{tag}] best epoch {best_epoch} | TEST AUC {metrics_out['test']['auc']:.4f} "
              f"MAP@10 {metrics_out['test']['map@10']:.4f} NDCG@10 {metrics_out['test']['ndcg@10']:.4f} "
              f"HR@10 {metrics_out['test']['hr@10']:.4f} | {elapsed:.0f}s", flush=True)
    return summary


# ---------------------------------------------------------------------------
# MLP training
# ---------------------------------------------------------------------------

def train_mlp(dataset: SequenceDataset, seed: int = config.SEED, epochs: int = 25,
              patience: int = 5, batch_size: int = 1024, lr: float = 1e-3,
              weight_decay: float = 1e-5, n_neg: int = config.N_NEG_TRAIN,
              device: str | None = None, tag: str = "MLP", verbose: bool = True) -> dict:
    """Train the non-sequential ID-embedding MLP baseline with BCE."""
    set_seed(seed)
    dev = get_device(device)
    model = build_model("MLP", dataset, dev)
    n_params = count_parameters(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    train_df = dataset.split_df[dataset.split_df["split"] == "train"]
    users_all = train_df["user_idx"].to_numpy(dtype=np.int64)
    items_all = train_df["item_idx"].to_numpy(dtype=np.int64)
    n = len(users_all)
    val_cand = dataset.candidates[dataset.candidates["split"] == "val"].reset_index(drop=True)

    best_score, best_epoch, bad, best_state = -1.0, 0, 0, None
    log_rows = []
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        order = rng.permutation(n)
        total_loss, total_n = 0.0, 0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            u_np = users_all[idx]
            pos_np = items_all[idx]
            neg_np = sample_negatives(u_np, dataset, n_neg, rng)
            u = torch.from_numpy(u_np).to(dev)
            pos = torch.from_numpy(pos_np).to(dev)
            neg = torch.from_numpy(neg_np).to(dev)
            pos_logits = model(u, pos)
            neg_logits = model(u.unsqueeze(1).expand(-1, n_neg).reshape(-1),
                               neg.reshape(-1)).reshape(-1, n_neg)
            logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
            labels = torch.zeros_like(logits)
            labels[:, 0] = 1.0
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(idx)
            total_n += len(idx)
        train_loss = total_loss / max(total_n, 1)

        val_scores = score_candidates_mlp(model, dataset, "val", dev)
        val_m = evaluate_candidates(val_cand, val_scores)
        dt = time.time() - t0
        if dev.type == "mps":
            torch.mps.empty_cache()
        log_rows.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                         "val_auc": round(val_m["auc"], 5), "val_map@10": round(val_m["map@10"], 5),
                         "val_ndcg@10": round(val_m["ndcg@10"], 5), "val_hr@10": round(val_m["hr@10"], 5),
                         "epoch_time_s": round(dt, 2)})
        if verbose:
            print(f"[{tag}] epoch {epoch:02d} loss {train_loss:.4f} val_auc {val_m['auc']:.4f} "
                  f"val_ndcg {val_m['ndcg@10']:.4f} ({dt:.1f}s)", flush=True)
        if val_m["ndcg@10"] > best_score + 1e-4:
            best_score, best_epoch, bad = val_m["ndcg@10"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"[{tag}] early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    model.load_state_dict(best_state)
    pd.DataFrame(log_rows).to_csv(config.LOG_DIR / f"{tag}.csv", index=False)
    metrics_out = {}
    for split in ("val", "test"):
        m, scores, cand = evaluate_split(model, "MLP", dataset, split, dev)
        save_per_user(tag, split, cand, scores)
        metrics_out[split] = m
    torch.save({"state_dict": best_state, "model_name": "MLP", "model_kwargs": {},
                "n_items": dataset.n_items, "n_users": dataset.n_users},
               config.MODEL_DIR / f"{tag}.pt")
    elapsed = time.time() - t_start
    summary = {"model": tag, "base_model": "MLP", "seed": seed, "params": n_params,
               "best_epoch": best_epoch, "epochs_run": len(log_rows), "elapsed_s": round(elapsed, 1),
               "val": metrics_out["val"], "test": metrics_out["test"]}
    with open(config.RESULTS_DIR / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"[{tag}] best epoch {best_epoch} | TEST AUC {metrics_out['test']['auc']:.4f} "
              f"MAP@10 {metrics_out['test']['map@10']:.4f} NDCG@10 {metrics_out['test']['ndcg@10']:.4f} "
              f"HR@10 {metrics_out['test']['hr@10']:.4f} | {elapsed:.0f}s", flush=True)
    return summary
