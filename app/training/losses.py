"""Masked multi-label losses for known labels; unknown labels are never negatives."""
import torch
import torch.nn.functional as F


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, known: torch.Tensor,
                           pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    mask = known.to(losses.dtype)
    denominator = mask.sum()
    if denominator.item() == 0:
        raise ValueError("Batch contains no known labels; check the annotation CSV and uncertainty policy.")
    return (losses * mask).sum() / denominator


def masked_focal_loss(logits: torch.Tensor, targets: torch.Tensor, known: torch.Tensor,
                      pos_weight: torch.Tensor | None = None, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1 - probabilities) * (1 - targets)
    focal = ((1 - p_t).clamp(min=0) ** gamma) * bce
    mask = known.to(focal.dtype)
    denominator = mask.sum()
    if denominator.item() == 0:
        raise ValueError("Batch contains no known labels; check the annotation CSV and uncertainty policy.")
    return (focal * mask).sum() / denominator
