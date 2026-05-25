from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=-1)
        probabilities = log_probabilities.exp()
        target_log_probs = log_probabilities.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        target_probs = probabilities.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        loss = -((1 - target_probs) ** self.gamma) * target_log_probs
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
