"""Shared multi-task prediction heads for trainable 6-DoF grasp scorers."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ScorerHeadBundle(nn.Module):
    """Maps penultimate embeddings `(B, D)` to quality score and physical auxiliary heads."""

    def __init__(
        self,
        in_dim: int,
        *,
        dropout: float = 0.1,
        num_object_classes: int = 88,
        distributional: bool = False,
        ordinal_bins: int = 1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.distributional = bool(distributional)
        self.ordinal_bins = int(ordinal_bins)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()

        if self.distributional:
            self.score_mean = nn.Linear(self.in_dim, 1)
            self.score_log_var = nn.Linear(self.in_dim, 1, bias=False)
        elif self.ordinal_bins > 1:
            self.score_head = nn.Linear(self.in_dim, self.ordinal_bins)
            self.score_res = nn.Linear(self.in_dim, 1)
            nn.init.zeros_(self.score_res.weight)
            nn.init.zeros_(self.score_res.bias)
            # Ordered expected quality levels covering [-0.2, 1.4] + unbounded zero-init residual.
            levels = torch.linspace(-0.2, 1.4, steps=self.ordinal_bins, dtype=torch.float32)
            self.register_buffer("ordinal_levels", levels, persistent=False)
        else:
            self.score_head = nn.Linear(self.in_dim, 1)

        self.coll_head = nn.Linear(self.in_dim, 1)
        self.empty_head = nn.Linear(self.in_dim, 1)
        self.obj_head = (
            nn.Linear(self.in_dim, int(num_object_classes)) if num_object_classes > 0 else None
        )

    def forward(self, features: Tensor, *, score_only: bool = False) -> dict[str, Tensor]:
        h = self.drop(features)
        out: dict[str, Tensor] = {}
        if self.distributional:
            mean = self.score_mean(h).squeeze(-1)
            log_var = self.score_log_var(h).squeeze(-1).clamp(-6.0, 2.0)
            out["score"] = mean if self.training else (mean - 0.25 * torch.exp(0.5 * log_var))
            if not score_only:
                out["quality_mean"] = mean
                out["quality_log_var"] = log_var
        elif self.ordinal_bins > 1:
            logits = self.score_head(h)
            probs = torch.softmax(logits.float(), dim=-1)
            base_score = (probs * self.ordinal_levels.to(probs.dtype)).sum(dim=-1)
            out["score"] = base_score + self.score_res(h).squeeze(-1).to(base_score.dtype)
            if not score_only:
                out["ordinal_logits"] = logits
        else:
            out["score"] = self.score_head(h).squeeze(-1)

        if not score_only:
            out["collision_logit"] = self.coll_head(h).squeeze(-1)
            out["empty_logit"] = self.empty_head(h).squeeze(-1)
            if self.obj_head is not None and (
                not self.training or any(p.requires_grad for p in self.obj_head.parameters())
            ):
                out["obj_id_logit"] = self.obj_head(h)
        return out
