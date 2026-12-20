"""PyTorch recommendation models.

Four course-scope architectures are implemented:
  * MLPRecommender   - ID embeddings + MLP (non-sequential NCF-style baseline)
  * CNN1DRecommender - multi-scale 1D convolutions over the rating sequence
  * LSTMRecommender  - LSTM encoder over the rating sequence
  * SASRecRecommender- lightweight causal self-attentive sequential model

Sequence models take item ids and rating levels as input, encode the history
into one 64-d user vector, and score candidate items with the tied item
embedding table.  All classes expose ``forward`` returning logits for the
next item and ``encode`` returning the history representation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class SequenceEncoderBase(nn.Module):
    """Common embedding tables and tied-item scoring."""

    def __init__(self, n_items: int, item_dim: int = 64, rating_dim: int = 8,
                 pad_item: int | None = None, pad_rating: int = config.RATING_LEVELS):
        super().__init__()
        self.n_items = n_items
        self.item_dim = item_dim
        self.pad_item = n_items if pad_item is None else pad_item
        self.pad_rating = pad_rating
        self.item_emb = nn.Embedding(n_items + 1, item_dim, padding_idx=self.pad_item)
        self.rating_emb = nn.Embedding(config.RATING_LEVELS + 1, rating_dim, padding_idx=self.pad_rating)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.rating_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_item].zero_()
            self.rating_emb.weight[self.pad_rating].zero_()

    def item_repr(self, item_idx: torch.Tensor) -> torch.Tensor:
        """Item representation used for both encoding and scoring (overridable)."""
        return self.item_emb(item_idx)

    def _post(self, h: torch.Tensor, items: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
        """Hook for models that add side information to the history vector."""
        return h

    def score_candidates(self, h: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Dot product between user vectors h [B, D] and item representations [B, D]."""
        return (h * self.item_repr(item_idx)).sum(dim=-1)


class MLPRecommender(nn.Module):
    """Non-sequential baseline: Embedding(user) || Embedding(item) -> MLP -> logit."""

    def __init__(self, n_users: int, n_items: int, embed_dim: int = 32,
                 hidden: tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.item_emb = nn.Embedding(n_items, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.02)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        layers: list[nn.Module] = []
        in_dim = embed_dim * 2
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_emb(user_idx), self.item_emb(item_idx)], dim=-1)
        return self.mlp(x).squeeze(-1)


class CNN1DRecommender(SequenceEncoderBase):
    """Multi-scale 1D-CNN over (item, rating) embeddings with masked mean pooling."""

    def __init__(self, n_items: int, item_dim: int = 64, rating_dim: int = 8,
                 branch_dim: int = 32, dropout: float = 0.2):
        super().__init__(n_items, item_dim, rating_dim)
        in_dim = item_dim + rating_dim
        self.branches = nn.ModuleList([
            nn.Conv1d(in_dim, branch_dim, kernel_size=k, padding=k // 2) for k in (2, 3, 5)
        ])
        # Residual projection keeps the identity signal available to the head.
        self.proj = nn.Linear(len(self.branches) * branch_dim, item_dim)
        self.drop = nn.Dropout(dropout)

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_repr(items), self.rating_emb(ratings)], dim=-1)  # [B, L, D]
        x = x.transpose(1, 2)                                                   # [B, D, L]
        mask = (items != self.pad_item).unsqueeze(1).float()                    # [B, 1, L]
        feats = []
        for conv in self.branches:
            # Even kernels add one position; crop back to the original length.
            h = F.relu(conv(x))[:, :, :x.size(-1)] * mask
            feats.append(h.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0))
        h = torch.cat(feats, dim=-1)
        out = self.drop(F.gelu(self.proj(h)))
        return self._post(out, items, ratings)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor,
                pos_items: torch.Tensor, neg_items: torch.Tensor):
        h = self.encode(items, ratings, lengths)
        pos = (h * self.item_repr(pos_items)).sum(-1)
        neg = (h.unsqueeze(1) * self.item_repr(neg_items)).sum(-1)
        return pos, neg


class LSTMRecommender(SequenceEncoderBase):
    """LSTM encoder; the last valid hidden state represents the user."""

    def __init__(self, n_items: int, item_dim: int = 64, rating_dim: int = 8,
                 hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__(n_items, item_dim, rating_dim)
        self.lstm = nn.LSTM(item_dim + rating_dim, hidden_dim, num_layers=1, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, item_dim))

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_repr(items), self.rating_emb(ratings)], dim=-1)
        out, _ = self.lstm(x)
        last = out[torch.arange(out.size(0), device=out.device), lengths.clamp(min=1) - 1]
        return self._post(self.out(last), items, ratings)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor,
                pos_items: torch.Tensor, neg_items: torch.Tensor):
        h = self.encode(items, ratings, lengths)
        pos = (h * self.item_repr(pos_items)).sum(-1)
        neg = (h.unsqueeze(1) * self.item_repr(neg_items)).sum(-1)
        return pos, neg


class SASRecRecommender(SequenceEncoderBase):
    """Lightweight SASRec: causal self-attention over item+rating tokens."""

    def __init__(self, n_items: int, item_dim: int = 64, rating_dim: int = 8,
                 n_heads: int = 2, n_layers: int = 2, dropout: float = 0.2,
                 max_len: int = config.MAX_SEQ_LEN):
        super().__init__(n_items, item_dim, rating_dim)
        self.max_len = max_len
        self.in_proj = nn.Linear(item_dim + rating_dim, item_dim)
        self.pos_emb = nn.Embedding(max_len, item_dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.emb_norm = nn.LayerNorm(item_dim)
        self.emb_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=item_dim, nhead=n_heads, dim_feedforward=item_dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(item_dim)

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = items.shape
        x = self.in_proj(torch.cat([self.item_repr(items), self.rating_emb(ratings)], dim=-1))
        pos = torch.arange(seq_len, device=items.device).unsqueeze(0)
        x = self.emb_drop(self.emb_norm(x + self.pos_emb(pos)))
        causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=items.device), diagonal=1)
        pad_mask = items == self.pad_item
        out = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        last = out[torch.arange(bsz, device=items.device), lengths.clamp(min=1) - 1]
        return self._post(self.out_norm(last), items, ratings)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, lengths: torch.Tensor,
                pos_items: torch.Tensor, neg_items: torch.Tensor):
        h = self.encode(items, ratings, lengths)
        pos = (h * self.item_repr(pos_items)).sum(-1)
        neg = (h.unsqueeze(1) * self.item_repr(neg_items)).sum(-1)
        return pos, neg


MODEL_REGISTRY = {
    "MLP": MLPRecommender,
    "CNN1D": CNN1DRecommender,
    "LSTM": LSTMRecommender,
    "SASRec": SASRecRecommender,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
