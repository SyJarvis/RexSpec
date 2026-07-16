from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from rexspec.models.dflash.base import extract_context_feature, sample


@dataclass(slots=True)
class DFlashGenerationStats:
    acceptance_lengths: list[int] = field(default_factory=list)
    advance_lengths: list[int] = field(default_factory=list)
    num_steps: int = 0
    accepted_draft_tokens: int = 0
    proposed_draft_tokens: int = 0
    acceptance_rate: float = 0.0
    avg_acceptance_length: float = 0.0
    avg_advance_length: float = 0.0


@dataclass(slots=True)
class DFlashGenerationResult:
    output_ids: torch.Tensor
    num_input_tokens: int
    num_output_tokens: int
    stats: DFlashGenerationStats
    time_to_first_token: float | None = None
    time_per_output_token: float | None = None
    total_decode_time: float | None = None


@torch.inference_mode()
def dflash_generate(
    draft,
    target,
    input_ids,
    max_new_tokens,
    temperature=0.0,
    stop_token_ids=None,
    block_size=None,
    return_stats: bool | None = None,
) -> DFlashGenerationResult | tuple[torch.Tensor, dict] | torch.Tensor:
    """
    target prefill
    extract target hidden
    draft predicts block
    target verifies block
    compare posterior
    accept tokens
    crop target KV cache
    update target_hidden
    """
    block_size = draft.block_size if block_size is None else block_size
    if block_size is None:
        raise ValueError("block_size must be provided when draft.block_size is not set.")
    if block_size < 2:
        raise ValueError("DFlash generation requires block_size >= 2.")

    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        mask_token_id = getattr(draft.config, "dflash_config", {}).get("mask_token_id")
    if mask_token_id is None:
        raise ValueError("draft must expose mask_token_id or config.dflash_config['mask_token_id'].")

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size),
        fill_value=mask_token_id,
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_start = _cuda_time(target.device)
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    past_key_values_target = output.past_key_values

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(output.logits, temperature)
    pending_draft_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)
    time_to_first_token = _cuda_time(target.device) - prefill_start

    decode_start = _cuda_time(target.device)
    acceptance_lengths = []
    advance_lengths = []
    start = input_ids.shape[1]
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = position_ids[:, start : start + block_size]
        noise_embedding = getattr(target.model, "language_model", target.model).embed_tokens(block_output_ids)

        # The bonus token from the previous verify round becomes this round's
        # anchor, but its hidden state is not available until it is committed.
        anchor_output = target(
            block_output_ids[:, :1],
            position_ids=block_position_ids[:, :1],
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=True,
        )
        past_key_values_target = anchor_output.past_key_values
        anchor_hidden = extract_context_feature(anchor_output.hidden_states, draft.target_layer_ids)
        target_hidden = torch.cat([pending_draft_hidden, anchor_hidden], dim=1)

        draft_cache_len = past_key_values_draft.get_seq_length()
        draft_position_ids = torch.cat(
            [
                torch.arange(draft_cache_len, start + 1, dtype=torch.long, device=target.device),
                torch.arange(start, start + block_size, dtype=torch.long, device=target.device),
            ],
        ).unsqueeze(0)
        draft_logits = target.lm_head(draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids,
            past_key_values=past_key_values_draft,
            use_cache=True,
            is_causal=False,
        )[:, -block_size+1:, :])
        past_key_values_draft.crop(start + 1)
        block_output_ids[:, 1:] = sample(draft_logits, temperature)

        output = target(
            block_output_ids[:, 1:],
            position_ids=block_position_ids[:, 1:],
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=True,
        )
        past_key_values_target = output.past_key_values

        posterior = torch.cat([sample(anchor_output.logits, temperature), sample(output.logits, temperature)], dim=1)
        acceptance_length = (block_output_ids[:, 1:] == posterior[:, : block_size - 1]).cumprod(dim=1).sum(dim=1)[0].item()
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        past_key_values_target.crop(start)
        pending_draft_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)[:, :acceptance_length, :]
        acceptance_lengths.append(acceptance_length)
        advance_lengths.append(acceptance_length + 1)
        if stop_token_ids is not None:
            stop_token_ids_tensor = torch.tensor(stop_token_ids, device=output_ids.device)
            if torch.isin(output_ids[:, num_input_tokens : start + 1], stop_token_ids_tensor).any():
                break
    output_ids = output_ids[:, : min(start + 1, max_length)]
    if stop_token_ids is not None:
        stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_token_indices = torch.isin(output_ids[0][num_input_tokens:], stop_token_ids).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]

    num_steps = len(acceptance_lengths)
    accepted_draft_tokens = sum(acceptance_lengths)
    proposed_draft_tokens = num_steps * (block_size - 1)
    stats = DFlashGenerationStats(
        acceptance_lengths=acceptance_lengths,
        advance_lengths=advance_lengths,
        num_steps=num_steps,
        accepted_draft_tokens=accepted_draft_tokens,
        proposed_draft_tokens=proposed_draft_tokens,
        acceptance_rate=(
            accepted_draft_tokens / proposed_draft_tokens
            if proposed_draft_tokens > 0
            else 0.0
        ),
        avg_acceptance_length=(
            accepted_draft_tokens / num_steps
            if num_steps > 0
            else 0.0
        ),
        avg_advance_length=(
            sum(advance_lengths) / num_steps
            if num_steps > 0
            else 0.0
        ),
    )
    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = _cuda_time(target.device) - decode_start
    result = DFlashGenerationResult(
        output_ids=output_ids.cpu(),
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        stats=stats,
        time_to_first_token=time_to_first_token,
        time_per_output_token=total_decode_time / max(num_output_tokens, 1),
        total_decode_time=total_decode_time,
    )

    if return_stats is True:
        return output_ids, {
            "acceptance_lengths": stats.acceptance_lengths,
            "advance_lengths": stats.advance_lengths,
            "num_steps": stats.num_steps,
            "num_accepted_tokens": stats.accepted_draft_tokens,
            "num_proposed_tokens": stats.proposed_draft_tokens,
            "accepted_draft_tokens": stats.accepted_draft_tokens,
            "proposed_draft_tokens": stats.proposed_draft_tokens,
            "acceptance_rate": stats.acceptance_rate,
            "avg_acceptance_length": stats.avg_acceptance_length,
            "avg_advance_length": stats.avg_advance_length,
        }
    if return_stats is False:
        return output_ids
    return result


def _cuda_time(device) -> float:
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


__all__ = ["DFlashGenerationResult", "DFlashGenerationStats", "dflash_generate"]
