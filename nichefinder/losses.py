"""Loss functions used by the MIL models."""

import torch

import torch.nn as nn

import torch.nn.functional as F

from typing import Optional, Union, Dict, Tuple, Any


class HardSampleWeightedBCEWithLogitsLoss(nn.Module):
    """Binary BCE-with-logits loss with focal-style hard-sample weighting."""

    def __init__(
        self,
        gamma: float = 2.0,
        min_weight: float = 0.0,
        reduction: str = "mean",
        pos_weight=None,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")
        if not (0.0 <= min_weight <= 1.0):
            raise ValueError(f"min_weight must be in [0, 1], got {min_weight}")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"reduction must be one of none, mean, sum; got {reduction}")
        self.gamma = float(gamma)
        self.min_weight = float(min_weight)
        self.reduction = reduction
        if pos_weight is not None:
            weight_tensor = torch.as_tensor(pos_weight, dtype=torch.float32)
        else:
            weight_tensor = None
        self.register_buffer("_pos_weight", weight_tensor, persistent=False)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(dtype=input.dtype)
        pos_weight = self._pos_weight
        if pos_weight is not None and pos_weight.device != input.device:
            pos_weight = pos_weight.to(input.device)
        bce = F.binary_cross_entropy_with_logits(
            input,
            target,
            pos_weight=pos_weight,
            reduction="none",
        )
        prob = torch.sigmoid(input)
        pt = target * prob + (1.0 - target) * (1.0 - prob)
        hard_weight = (1.0 - pt).clamp_min(0.0).pow(self.gamma)
        if self.min_weight > 0.0:
            hard_weight = hard_weight.clamp_min(self.min_weight)
        loss = bce * hard_weight
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def _prepare_sample_weight(
    sample_weight: Optional[torch.Tensor],
    reference: torch.Tensor,
) -> Optional[torch.Tensor]:
    if sample_weight is None:
        return None
    weights = sample_weight.to(device=reference.device, dtype=reference.dtype).view(-1)
    if weights.numel() == 0:
        return None
    return weights.clamp_min(0.0)


def _weighted_hard_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 0.0,
    min_weight: float = 0.0,
    sample_weight: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    targets = targets.to(device=logits.device, dtype=logits.dtype)
    if targets.shape != logits.shape:
        targets = targets.view(-1)
        while targets.dim() < logits.dim():
            targets = targets.unsqueeze(0)
        targets = targets.expand_as(logits)
    pos_weight_tensor = pos_weight
    if pos_weight_tensor is not None and pos_weight_tensor.device != logits.device:
        pos_weight_tensor = pos_weight_tensor.to(logits.device)
    loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight_tensor,
        reduction="none",
    )
    if gamma > 0.0 or min_weight > 0.0:
        prob = torch.sigmoid(logits)
        pt = targets * prob + (1.0 - targets) * (1.0 - prob)
        hard_weight = (1.0 - pt).clamp_min(0.0).pow(float(gamma))
        if min_weight > 0.0:
            hard_weight = hard_weight.clamp_min(float(min_weight))
        loss = loss * hard_weight

    weights = _prepare_sample_weight(sample_weight, logits)
    if weights is None:
        return loss.mean()
    while weights.dim() < loss.dim():
        weights = weights.unsqueeze(0)
    weights = weights.expand_as(loss)
    denom = weights.sum().clamp_min(1e-6)
    return (loss * weights).sum() / denom


class FlexibleInstanceCrossEntropyLoss(nn.Module):
    """Cross-entropy that accepts flat, column, or one-hot instance targets."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"reduction must be one of none, mean, sum; got {reduction}")
        self.reduction = reduction

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if input.numel() == 0 or input.size(0) == 0:
            return input.sum()
        if target.dim() > 1:
            if target.size(-1) == input.size(-1):
                target = target.argmax(dim=-1)
            else:
                target = target.reshape(target.size(0), -1)[:, 0]
        target = target.reshape(-1).to(device=input.device, dtype=torch.long)
        if target.numel() == 0:
            return input.sum()
        if target.numel() != input.size(0):
            target = target[: input.size(0)]
        target = target.clamp(0, input.size(-1) - 1)
        return F.cross_entropy(input.float(), target, reduction=self.reduction)
