"""GAN-based synthetic rating-sequence generation for data augmentation.

Design
------
A full item vocabulary of 9,724 movies is too sparse for a sequence GAN, so
items are first compressed into K=64 clusters (K-Means on train-only SVD
factors + genre + popularity).  A rating event becomes a token
``cluster * 10 + rating_level`` (640 tokens), which keeps the discrete
structure of a rating sequence while making the generator trainable.

* Generator: noise -> LSTM -> Gumbel-Softmax tokens (straight-through).
* Discriminator: token embedding -> multi-kernel 1D CNN with spectral norm.
* Objective: hinge GAN loss.
* Decoding: a generated cluster token is mapped back to a real train-seen
  movie from that cluster; the generated rating level gives the rating.
* Augmentation: decoded synthetic sequences are appended as extra training
  sequences for the sequential recommenders (validation/test untouched).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from . import config
from .data import SequenceDataset, build_side_features
from .metrics import TOP_K
from .trainer import get_device, set_seed

N_LEVELS = config.RATING_LEVELS
LENGTH = 20


# ---------------------------------------------------------------------------
# Token space
# ---------------------------------------------------------------------------

@dataclass
class TokenSpace:
    n_clusters: int
    n_levels: int
    item_cluster: np.ndarray          # (n_items,) cluster id
    cluster_pools: list[np.ndarray]   # train-seen items per cluster
    vocab: int                        # n_clusters * n_levels
    cluster_sizes: np.ndarray

    def encode_sequence(self, items: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        return self.item_cluster[items].astype(np.int64) * self.n_levels + ratings.astype(np.int64)


def fit_token_space(dataset: SequenceDataset, side: dict, n_clusters: int = 64,
                    seed: int = config.SEED) -> TokenSpace:
    """Cluster movies using train-only signals; every cluster has >=1 train item."""
    train = dataset.split_df[dataset.split_df["split"] == "train"]
    X = csr_matrix(
        (train["rating"].to_numpy(dtype=np.float32),
         (train["user_idx"].to_numpy(), train["item_idx"].to_numpy())),
        shape=(dataset.n_users, dataset.n_items),
    )
    svd = TruncatedSVD(n_components=24, random_state=seed)
    U = svd.fit_transform(X)
    V = svd.components_.T  # (n_items, 24)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)

    genre = side["genre_matrix"]
    pop = np.log1p(side["item_count"])
    pop = pop / max(pop.max(), 1e-8)
    feats = np.concatenate([0.9 * V, 0.45 * genre, 0.35 * pop[:, None]], axis=1).astype(np.float32)

    seen_items = np.where(side["item_count"] > 0)[0]
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    km.fit(feats[seen_items])
    item_cluster = km.predict(feats).astype(np.int64)

    pools = []
    sizes = []
    for c in range(n_clusters):
        members = np.where((item_cluster == c) & (side["item_count"] > 0))[0].astype(np.int64)
        # Sort by popularity so decoding can prefer reasonably common items.
        order = np.argsort(-side["item_count"][members], kind="stable")
        pools.append(members[order])
        sizes.append(len(members))
    assert min(sizes) > 0, "empty cluster after KMeans"
    return TokenSpace(n_clusters=n_clusters, n_levels=N_LEVELS, item_cluster=item_cluster,
                      cluster_pools=pools, vocab=n_clusters * N_LEVELS,
                      cluster_sizes=np.asarray(sizes))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, vocab: int, latent_dim: int = 32, hidden_dim: int = 64,
                 length: int = LENGTH):
        super().__init__()
        self.length = length
        self.latent_dim = latent_dim
        self.pos_emb = nn.Embedding(length, latent_dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.lstm = nn.LSTM(latent_dim, hidden_dim, num_layers=1, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab)

    def forward(self, z: torch.Tensor, tau: float = 1.0):
        pos = self.pos_emb(torch.arange(self.length, device=z.device)).unsqueeze(0)
        x = z.unsqueeze(1) + pos
        h, _ = self.lstm(x)
        logits = self.out(h)
        probs = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
        return probs, logits


class Discriminator(nn.Module):
    """Order-aware critic: token+position embedding -> GRU -> masked mean pool."""

    def __init__(self, vocab: int, emb_dim: int = 32, hidden_dim: int = 64,
                 length: int = LENGTH, emb_std: float = 0.1):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab + 1, emb_dim, padding_idx=vocab)
        nn.init.normal_(self.emb.weight, std=emb_std)
        with torch.no_grad():
            self.emb.weight[vocab].zero_()
        self.pos_emb = nn.Embedding(length, emb_dim)
        nn.init.normal_(self.pos_emb.weight, std=emb_std * 0.5)
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.utils.spectral_norm(nn.Linear(hidden_dim * 2, 1))

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        L = token_ids.size(1)
        return self.emb(token_ids) + self.pos_emb(torch.arange(L, device=token_ids.device)).unsqueeze(0)

    def embed_probs(self, probs: torch.Tensor) -> torch.Tensor:
        L = probs.size(1)
        return probs @ self.emb.weight[: self.vocab] + self.pos_emb(
            torch.arange(L, device=probs.device)).unsqueeze(0)

    def forward(self, emb_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # emb_seq: [B, L, E], mask: [B, L] with 1 for valid tokens
        h, _ = self.gru(emb_seq)
        lengths = mask.sum(1).long().clamp(min=1)
        mean_pool = (h * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1).float()
        last = h[torch.arange(h.size(0), device=h.device), lengths - 1]
        return self.fc(torch.cat([mean_pool, last], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sequence_windows(dataset: SequenceDataset, token_space: TokenSpace,
                      length: int = LENGTH) -> list[np.ndarray]:
    windows = []
    for u in range(dataset.n_users):
        toks = token_space.encode_sequence(dataset.train_seq[u], dataset.train_rating[u])
        if len(toks) >= length:
            for start in range(0, len(toks) - length + 1, 5):
                windows.append(toks[start:start + length])
        else:
            pad = np.full(length, token_space.vocab, dtype=np.int64)
            pad[:len(toks)] = toks
            windows.append(pad)
    return windows


def _sample_batch(windows: list[np.ndarray], batch: int, rng: np.random.Generator,
                  pad_id: int, device: torch.device):
    idx = rng.integers(0, len(windows), size=batch)
    toks = np.stack([windows[i] for i in idx]).astype(np.int64)
    mask = (toks != pad_id).astype(np.float32)
    return torch.from_numpy(toks).to(device), torch.from_numpy(mask).to(device)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gan(dataset: SequenceDataset, token_space: TokenSpace, steps: int = 1500,
              batch_size: int = 128, latent_dim: int = 32, lr: float = 2e-4,
              emb_dim: int = 32, emb_std: float = 0.2, d_steps: int = 1, marg_weight: float = 2.0,
              seed: int = config.SEED, device: str | None = None,
              tag: str = "gan", verbose: bool = True) -> dict:
    set_seed(seed)
    dev = get_device(device)
    rng = np.random.default_rng(seed)
    vocab = token_space.vocab
    windows = _sequence_windows(dataset, token_space)
    G = Generator(vocab, latent_dim).to(dev)
    D = Discriminator(vocab, emb_dim=emb_dim, emb_std=emb_std).to(dev)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))

    # Empirical unigram distribution of real training tokens (for moment matching).
    all_real_tokens = np.concatenate([
        token_space.encode_sequence(dataset.train_seq[u], dataset.train_rating[u])
        for u in range(dataset.n_users)
    ])
    p_real = torch.from_numpy(
        np.bincount(all_real_tokens, minlength=vocab).astype(np.float32) / len(all_real_tokens)
    ).to(dev)
    # Warm-start the output bias with the real unigram log-probabilities so the
    # generator starts from the empirical marginal; adversarial training then
    # focuses on sequential structure.
    with torch.no_grad():
        G.out.bias.copy_(torch.log(p_real + 1e-8))
        G.out.weight.mul_(0.3)

    log_rows = []
    t_start = time.time()
    for step in range(1, steps + 1):
        tau = max(0.5, 1.0 - 0.5 * step / steps)
        mask_fake = torch.ones(batch_size, LENGTH, device=dev)
        z = torch.randn(batch_size, latent_dim, device=dev)
        with torch.no_grad():
            probs_d, _ = G(z, tau=tau)
            fake_emb_d = D.embed_probs(probs_d)

        # ---- Discriminator step(s) ----
        for _ in range(d_steps):
            real_tok, real_mask = _sample_batch(windows, batch_size, rng, vocab, dev)
            real_emb = D.embed_tokens(real_tok)
            d_real = D(real_emb, real_mask)
            d_fake = D(fake_emb_d, mask_fake)
            d_loss = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real)) +
                      F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
            opt_d.zero_grad()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 5.0)
            opt_d.step()

        # ---- Generator step (discriminator frozen) ----
        for p in D.parameters():
            p.requires_grad_(False)
        z = torch.randn(batch_size, latent_dim, device=dev)
        probs, g_logits = G(z, tau=tau)
        fake_emb = D.embed_probs(probs)
        g_adv = F.binary_cross_entropy_with_logits(D(fake_emb, mask_fake), torch.ones(batch_size, device=dev))
        # Differentiable marginal computed from the soft logits (lower variance
        # than the straight-through hard samples).
        soft_hist = F.softmax(g_logits, dim=-1).mean(dim=(0, 1))
        marg_loss = -(p_real * torch.log(soft_hist + 1e-8)).sum()
        g_loss = g_adv + marg_weight * marg_loss
        opt_g.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
        opt_g.step()
        for p in D.parameters():
            p.requires_grad_(True)

        if step % 100 == 0 or step == 1:
            row = {"step": step, "d_loss": float(d_loss.item()), "g_loss": float(g_loss.item()),
                   "d_real": float(torch.sigmoid(d_real).mean().item()),
                   "d_fake": float(torch.sigmoid(d_fake).mean().item()),
                   "marg_loss": float(marg_loss.item()),
                   "tau": tau, "elapsed_s": round(time.time() - t_start, 1)}
            log_rows.append(row)
            if verbose and (step % 100 == 0 or step == 1):
                print(f"[GAN] step {step:04d} D {row['d_loss']:.3f} G {row['g_loss']:.3f} "
                      f"D(real) {row['d_real']:.3f} D(fake) {row['d_fake']:.3f} "
                      f"marg {row['marg_loss']:.3f}", flush=True)

    pd.DataFrame(log_rows).to_csv(config.LOG_DIR / f"{tag}.csv", index=False)
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "vocab": vocab, "latent_dim": latent_dim,
                "emb_dim": emb_dim, "emb_std": emb_std},
               config.MODEL_DIR / f"{tag}.pt")
    if dev.type == "mps":
        torch.mps.empty_cache()
    return {"G": G, "D": D, "log": log_rows, "steps": steps, "elapsed_s": time.time() - t_start}


@torch.no_grad()
def generate_tokens(G: Generator, n: int, latent_dim: int, device: torch.device,
                    seed: int = config.SEED, tau: float = 0.8) -> np.ndarray:
    G.eval()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    outs = []
    for start in range(0, n, 256):
        b = min(256, n - start)
        z = torch.randn(b, latent_dim, generator=rng).to(device)
        probs, _ = G(z, tau=tau)
        outs.append(probs.argmax(dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def decode_tokens(tokens: np.ndarray, token_space: TokenSpace, side_count: np.ndarray,
                  seed: int = config.SEED, top_pool: int | None = None):
    """Map tokens (N, L) back to real movie ids and rating levels."""
    rng = np.random.default_rng(seed + 777)
    n, length = tokens.shape
    items_out = np.zeros((n, length), dtype=np.int64)
    levels_out = tokens % token_space.n_levels
    clusters = tokens // token_space.n_levels
    for i in range(n):
        chosen: set[int] = set()
        for t in range(length):
            pool = token_space.cluster_pools[int(clusters[i, t])]
            if top_pool is not None:
                pool = pool[:top_pool]
            # Popularity-weighted decoding keeps the long-tail share close to real data.
            w = np.asarray(side_count[pool], dtype=np.float64) + 1e-6
            w = w / w.sum()
            pick = int(rng.choice(pool, p=w))
            tries = 0
            while pick in chosen and tries < 8:
                pick = int(rng.choice(pool, p=w))
                tries += 1
            chosen.add(pick)
            items_out[i, t] = pick
    return items_out, levels_out.astype(np.int64)


def unigram_tokens(dataset: SequenceDataset, token_space: TokenSpace, n: int, length: int,
                   seed: int = config.SEED) -> np.ndarray:
    """Control: i.i.d. sampling from the empirical token distribution."""
    rng = np.random.default_rng(seed + 999)
    toks = np.concatenate([
        token_space.encode_sequence(dataset.train_seq[u], dataset.train_rating[u])
        for u in range(dataset.n_users)
    ])
    return rng.choice(toks, size=(n, length), replace=True)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment_dataset(base: SequenceDataset, synth_items: list[np.ndarray],
                    synth_ratings: list[np.ndarray]) -> SequenceDataset:
    """Append synthetic sequences as extra training users (eval users unchanged)."""
    seqs = list(base.train_seq)
    rats = list(base.train_rating)
    unseen = list(base.unseen_train)
    su, se, st, sr = (list(base.sample_user), list(base.sample_end),
                      list(base.sample_target), list(base.sample_rating))
    all_items = np.arange(base.n_items, dtype=np.int64)
    for k, (it, rt) in enumerate(zip(synth_items, synth_ratings)):
        uid = len(seqs)
        seqs.append(np.asarray(it, dtype=np.int64))
        rats.append(np.asarray(rt, dtype=np.int64))
        unseen.append(np.setdiff1d(all_items, it, assume_unique=False))
        for t in range(1, len(it)):
            su.append(uid)
            se.append(t)
            st.append(int(it[t]))
            sr.append(int(rt[t]))
    return dataclasses.replace(
        base, train_seq=seqs, train_rating=rats, unseen_train=unseen,
        sample_user=np.asarray(su, dtype=np.int64), sample_end=np.asarray(se, dtype=np.int64),
        sample_target=np.asarray(st, dtype=np.int64), sample_rating=np.asarray(sr, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def diagnostics(real_items: np.ndarray, real_levels: np.ndarray,
                synth_items: np.ndarray, synth_levels: np.ndarray,
                side: dict) -> dict:
    """Distribution comparison between real train sequences and synthetic ones."""
    real_levels = real_levels.ravel()
    synth_levels = synth_levels.ravel()
    p_real = np.bincount(real_levels, minlength=N_LEVELS) / len(real_levels)
    p_syn = np.bincount(synth_levels, minlength=N_LEVELS) / len(synth_levels)

    genre = side["genre_matrix"]
    real_g = genre[real_items.ravel()].mean(0)
    syn_g = genre[synth_items.ravel()].mean(0)
    real_g = real_g / real_g.sum()
    syn_g = syn_g / syn_g.sum()

    count = side["item_count"]
    seen = count > 0
    real_unique = len(np.unique(real_items))
    syn_unique = len(np.unique(synth_items))
    real_longtail = float((count[real_items.ravel()] <= 5).mean())
    syn_longtail = float((count[synth_items.ravel()] <= 5).mean())
    real_rep = float((real_items[:, 1:] == real_items[:, :-1]).mean())
    syn_rep = float((synth_items[:, 1:] == synth_items[:, :-1]).mean())

    # Unique-item ratio inside each sequence (diversity)
    real_div = np.mean([len(np.unique(row)) / row.shape[0] for row in real_items])
    syn_div = np.mean([len(np.unique(row)) / row.shape[0] for row in synth_items])

    return {
        "rating_tv_distance": _tv(p_real, p_syn),
        "rating_real": p_real.tolist(),
        "rating_synth": p_syn.tolist(),
        "genre_tv_distance": _tv(real_g, syn_g),
        "genre_real": real_g.tolist(),
        "genre_synth": syn_g.tolist(),
        "item_coverage_real": real_unique / int(seen.sum()),
        "item_coverage_synth": syn_unique / int(seen.sum()),
        "longtail_share_real": real_longtail,
        "longtail_share_synth": syn_longtail,
        "adjacent_repeat_real": real_rep,
        "adjacent_repeat_synth": syn_rep,
        "intra_seq_diversity_real": float(real_div),
        "intra_seq_diversity_synth": float(syn_div),
        "n_synth_sequences": int(synth_items.shape[0]),
    }
