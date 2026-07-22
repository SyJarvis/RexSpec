"""Loss helpers for Qwen3 DFlash training."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass(slots=True)
class DFlashLossResult:
    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)


def dflash_block_kl(
    *,
    id_tensor,
    target_hidden,
    verifier_last_hidden,
    anchor: int,
    draft,
    embed,
    lm_head,
    args,
    device,
    torch_module,
):
    """Compute KL with target context ending immediately before the anchor."""

    context_hidden = target_hidden[:anchor].unsqueeze(0)
    draft_ids = torch_module.full(
        (args.block_size,),
        args.mask_token_id,
        dtype=torch_module.long,
        device=device,
    )
    draft_ids[0] = id_tensor[anchor]
    position_ids = torch_module.cat(
        [
            torch_module.arange(anchor, dtype=torch_module.long, device=device),
            torch_module.arange(
                anchor,
                anchor + args.block_size,
                dtype=torch_module.long,
                device=device,
            ),
        ]
    ).unsqueeze(0)
    train_steps = min(
        args.rollout_steps,
        args.block_size - 1,
        id_tensor.shape[0] - anchor - 1,
    )
    if train_steps < 1:
        return torch_module.tensor(0.0, device=device)

    draft_hidden = draft(
        target_hidden=context_hidden,
        noise_embedding=embed(draft_ids).unsqueeze(0),
        position_ids=position_ids,
        use_cache=False,
    )
    student_logits = lm_head(draft_hidden[:, 1 : train_steps + 1, :])
    teacher_logits = lm_head(
        verifier_last_hidden[anchor : anchor + train_steps].unsqueeze(0)
    )
    teacher_probs = torch_module.softmax(teacher_logits.float(), dim=-1)
    student_log_probs = torch_module.log_softmax(student_logits.float(), dim=-1)
    elementwise_loss = torch_module.nn.functional.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
        log_target=False,
    ).sum(dim=-1)
    positions = torch_module.arange(
        1,
        train_steps + 1,
        device=device,
        dtype=elementwise_loss.dtype,
    )
    weights = torch_module.exp(
        -((positions - 1).clamp(min=0)) / args.dflash_decay_gamma
    )
    return (elementwise_loss * weights.unsqueeze(0)).sum() / weights.sum().clamp_min(
        1e-8
    )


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


__all__ = ["DFlashLossResult", "dflash_block_kl", "dflash_cross_entropy"]
