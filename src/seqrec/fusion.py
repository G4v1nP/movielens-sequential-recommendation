"""Side-information fusion models.

Item representation:
    e_item = e_id + MLP([genres(20), log-count, mean-rating, std-rating, year])
User representation:
    h_user = h_sequence + MLP(weighted mean genre profile of the history)
The last linear layer of both side projections is zero-initialised, so a fused
model starts as its exact backbone and then learns how much side signal helps.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .models import CNN1DRecommender, LSTMRecommender, SASRecRecommender


class SideInfoMixin:
    """Adds train-only item metadata and history genre preferences."""

    def _init_side(self, side_matrix, n_genres: int, dropout: float = 0.1,
                   use_user_pref: bool = True, use_item_side: bool = True):
        sm = torch.as_tensor(side_matrix, dtype=torch.float32)
        pad = torch.zeros(1, sm.size(1), dtype=torch.float32)
        self.register_buffer("side_matrix", torch.cat([sm, pad], dim=0))
        self.n_genres = n_genres
        self.use_user_pref = use_user_pref
        self.use_item_side = use_item_side
        side_dim = sm.size(1)
        d = self.item_dim

        if use_item_side:
            self.side_proj = nn.Sequential(
                nn.Linear(side_dim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
            )
            # Zero-init the final projection: fused model starts identical to backbone.
            nn.init.zeros_(self.side_proj[-1].weight)
            nn.init.zeros_(self.side_proj[-1].bias)
        else:
            self.side_proj = None

        if use_user_pref:
            self.genre_proj = nn.Sequential(
                nn.Linear(n_genres, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
            )
            nn.init.zeros_(self.genre_proj[-1].weight)
            nn.init.zeros_(self.genre_proj[-1].bias)
        else:
            self.genre_proj = None

    def item_repr(self, item_idx: torch.Tensor) -> torch.Tensor:
        base = self.item_emb(item_idx)
        if self.side_proj is None:
            return base
        return base + self.side_proj(self.side_matrix[item_idx])

    def _post(self, h: torch.Tensor, items: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
        if self.genre_proj is None:
            return h
        mask = (items != self.pad_item).float()
        genre = self.side_matrix[items][:, :, : self.n_genres]          # [B, L, G]
        # Rating levels 0..9 -> weights 0.1..1.0, zeroed on padding.
        w = (ratings.float() + 1.0) / 10.0 * mask
        pref = (genre * w.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return h + self.genre_proj(pref)


class FusionCNN1D(SideInfoMixin, CNN1DRecommender):
    def __init__(self, n_items: int, side_matrix, n_genres: int, **kwargs):
        use_user_pref = kwargs.pop("use_user_pref", True)
        use_item_side = kwargs.pop("use_item_side", True)
        CNN1DRecommender.__init__(self, n_items, **kwargs)
        self._init_side(side_matrix, n_genres, use_user_pref=use_user_pref,
                        use_item_side=use_item_side)


class FusionLSTM(SideInfoMixin, LSTMRecommender):
    def __init__(self, n_items: int, side_matrix, n_genres: int, **kwargs):
        use_user_pref = kwargs.pop("use_user_pref", True)
        use_item_side = kwargs.pop("use_item_side", True)
        LSTMRecommender.__init__(self, n_items, **kwargs)
        self._init_side(side_matrix, n_genres, use_user_pref=use_user_pref,
                        use_item_side=use_item_side)


class FusionSASRec(SideInfoMixin, SASRecRecommender):
    def __init__(self, n_items: int, side_matrix, n_genres: int, **kwargs):
        use_user_pref = kwargs.pop("use_user_pref", True)
        use_item_side = kwargs.pop("use_item_side", True)
        SASRecRecommender.__init__(self, n_items, **kwargs)
        self._init_side(side_matrix, n_genres, use_user_pref=use_user_pref,
                        use_item_side=use_item_side)


FUSION_REGISTRY = {
    "FusionCNN1D": FusionCNN1D,
    "FusionLSTM": FusionLSTM,
    "FusionSASRec": FusionSASRec,
}
