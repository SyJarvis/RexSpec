"""Loss helpers for Qwen3 DFlash training."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass(slots=True)
class DFlashLossResult:
    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)


def dflash_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_mask: torch.Tensor | None = None,
    position_weights: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> DFlashLossResult:
    """Compute token CE with optional DFlash position weighting."""

    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, seq, vocab].")
    if labels.shape != logits.shape[:2]:
        raise ValueError("labels must have shape [batch, seq].")

    per_token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape_as(labels)

    active = labels.ne(ignore_index)
    if loss_mask is not None:
        active = active & loss_mask.bool()

    weights = torch.ones_like(per_token_loss)
    if position_weights is not None:
        if position_weights.ndim != 1:
            raise ValueError("position_weights must be a 1D tensor.")
        if position_weights.numel() < labels.shape[1]:
            raise ValueError("position_weights is shorter than the sequence length.")
        weights = weights * position_weights[: labels.shape[1]].view(1, -1)

    weighted_loss = per_token_loss * weights * active.to(per_token_loss.dtype)
    denominator = (weights * active.to(weights.dtype)).sum().clamp_min(1.0)
    loss = weighted_loss.sum() / denominator

    with torch.no_grad():
        predictions = logits.argmax(dim=-1)
        correct = (predictions == labels) & active
        token_count = int(active.sum().item())
        accuracy = float(correct.sum().item() / token_count) if token_count else 0.0

    return DFlashLossResult(
        loss=loss,
        metrics={
            "token_accuracy": accuracy,
            "token_count": float(token_count),
        },
    )


__all__ = ["DFlashLossResult", "dflash_cross_entropy"]
