"""Competitive Margin Equalization Loss for single-label classification."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CMELoss(nn.Module):
    """Use training counts in classifier index order. Keep one instance across epochs."""

    def __init__(self, samples_per_cls, cm_weight=0.2, max_margin=0.3):
        super().__init__()
        counts = torch.as_tensor(samples_per_cls, dtype=torch.float32)
        if counts.ndim != 1 or counts.numel() < 2 or not torch.isfinite(counts).all() or (counts <= 0).any():
            raise ValueError("Expected positive training counts for at least two classes")
        if not all(math.isfinite(x) and x >= 0 for x in (cm_weight, max_margin)):
            raise ValueError("cm_weight and max_margin must be finite and nonnegative")
        self.cm_weight = cm_weight
        inv = counts.double().pow(-0.25)
        self.register_buffer("class_margins", (max_margin * inv / inv.max()).float())
        self.register_buffer("pos_grad", torch.zeros_like(counts))
        self.register_buffer("neg_grad", torch.zeros_like(counts))
        self.register_buffer("pos_neg", torch.ones_like(counts))

    def forward(self, logits, targets):
        if logits.ndim != 2 or logits.size(1) != self.class_margins.numel():
            raise ValueError("Expected logits of shape [batch, number of classes]")
        if targets.shape != logits.shape[:1] or targets.dtype != torch.long:
            raise ValueError("Expected one integer class index (torch.long) per sample")
        if logits.size(0) == 0:
            return logits.sum()
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        y = F.one_hot(targets, logits.size(1)).to(logits.dtype)
        neg = torch.sigmoid(12.0 * (self.pos_neg - 0.8))
        pos = 1.0 + 4.0 * (1.0 - neg)
        weights = pos * y + neg * (1.0 - y)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        eql = (bce * weights).sum() / logits.size(0)

        # Only the weighted sigmoid term contributes to the running statistics.
        if self.training:
            with torch.no_grad():
                grad = (logits.sigmoid() - y).abs() * weights
                self.pos_grad.add_((grad * y).sum(0))
                self.neg_grad.add_((grad * (1.0 - y)).sum(0))
                self.pos_neg.copy_(self.pos_grad / self.neg_grad.clamp_min(1e-10))

        adjusted = logits - y * self.class_margins
        return eql + self.cm_weight * F.cross_entropy(adjusted, targets)
