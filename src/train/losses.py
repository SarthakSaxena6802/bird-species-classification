"""Loss functions for multi-label training (each species is its own yes/no)."""

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """BCE that down-weights easy examples, so rare species get more attention."""

    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


def get_loss(name):
    losses = {"bce": nn.BCEWithLogitsLoss, "focal": FocalLoss}
    assert name in losses, f"Unknown loss '{name}', choose from {list(losses)}"
    return losses[name]()
