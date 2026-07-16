"""RexSpec KL training approximation aligned to official inference context."""

from __future__ import annotations

from typing import Any


def dflash_base_block_kl(
    *,
    id_tensor: Any,
    target_hidden: Any,
    verifier_last_hidden: Any,
    anchor: int,
    draft: Any,
    embed: Any,
    lm_head: Any,
    args: Any,
    device: Any,
    torch_module: Any,
) -> Any:
    """Compute KL with target context ending immediately before the anchor."""

    context_len = anchor
    context_hidden = target_hidden[:context_len].unsqueeze(0)
    draft_ids = torch_module.full(
        (args.block_size,),
        args.mask_token_id,
        dtype=torch_module.long,
        device=device,
    )
    draft_ids[0] = id_tensor[anchor]
    context_positions = torch_module.arange(
        context_len, dtype=torch_module.long, device=device
    )
    draft_positions = torch_module.arange(
        anchor,
        anchor + args.block_size,
        dtype=torch_module.long,
        device=device,
    )
    position_ids = torch_module.cat(
        [context_positions, draft_positions]
    ).unsqueeze(0)
    noise_embedding = embed(draft_ids).unsqueeze(0)
    train_steps = min(
        args.rollout_steps,
        args.block_size - 1,
        id_tensor.shape[0] - anchor - 1,
    )
    if train_steps < 1:
        return torch_module.tensor(0.0, device=device)

    draft_hidden = draft(
        target_hidden=context_hidden,
        noise_embedding=noise_embedding,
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


__all__ = ["dflash_base_block_kl"]
