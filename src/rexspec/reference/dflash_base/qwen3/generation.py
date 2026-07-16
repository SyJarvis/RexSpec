"""Official-contract DFlash generation for Qwen3."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import DynamicCache

from rexspec.models.dflash.base import extract_context_feature, sample


@dataclass(slots=True)
class DFlashBaseGenerationStats:
    acceptance_lengths: list[int] = field(default_factory=list)
    advance_lengths: list[int] = field(default_factory=list)
    num_steps: int = 0
    accepted_draft_tokens: int = 0
    proposed_draft_tokens: int = 0
    acceptance_rate: float = 0.0
    avg_acceptance_length: float = 0.0
    avg_advance_length: float = 0.0
    target_forward_count: int = 0


@dataclass(slots=True)
class DFlashBaseGenerationResult:
    output_ids: torch.Tensor
    num_input_tokens: int
    num_output_tokens: int
    stats: DFlashBaseGenerationStats
    time_to_first_token: float | None = None
    time_per_output_token: float | None = None
    total_decode_time: float | None = None


@torch.inference_mode()
def dflash_base_generate(
    draft: Any,
    target: Any,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: list[int] | None = None,
    temperature: float = 0.0,
    block_size: int | None = None,
) -> DFlashBaseGenerationResult:
    """Generate with the official one-target-verify-per-round contract."""

    block_size = draft.block_size if block_size is None else int(block_size)
    if block_size < 2:
        raise ValueError("dflash_base requires block_size >= 2.")
    if block_size > draft.block_size:
        raise ValueError(
            f"Requested block_size={block_size} exceeds checkpoint block_size={draft.block_size}."
        )

    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("dflash_base draft checkpoint has no mask_token_id.")

    num_input_tokens = int(input_ids.shape[1])
    max_length = num_input_tokens + int(max_new_tokens)
    output_ids = torch.full(
        (1, max_length + block_size),
        mask_token_id,
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=target.device
    ).unsqueeze(0)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    prefill_start = _device_time(target.device)
    target_output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=target_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
        target_output.logits, temperature
    )
    target_hidden = extract_context_feature(
        target_output.hidden_states, draft.target_layer_ids
    )
    time_to_first_token = _device_time(target.device) - prefill_start

    decode_start = _device_time(target.device)
    start = num_input_tokens
    acceptance_lengths: list[int] = []
    advance_lengths: list[int] = []
    target_forward_count = 1
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = position_ids[:, start : start + block_size]
        noise_embedding = _target_embeddings(target, block_output_ids)
        draft_position_ids = position_ids[
            :, draft_cache.get_seq_length() : start + block_size
        ]
        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids,
            past_key_values=draft_cache,
            use_cache=True,
            is_causal=False,
        )
        draft_logits = target.lm_head(draft_hidden[:, 1 - block_size :, :])
        draft_cache.crop(start)
        block_output_ids[:, 1:] = sample(draft_logits, temperature)

        target_output = target(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=target_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        target_forward_count += 1
        posterior = sample(target_output.logits, temperature)
        acceptance_length = int(
            (
                (block_output_ids[:, 1:] == posterior[:, :-1])
                .cumprod(dim=1)
                .sum(dim=1)[0]
                .item()
            )
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[
            :, acceptance_length
        ]
        start += acceptance_length + 1
        target_cache.crop(start)
        draft_cache.crop(start)
        target_hidden = extract_context_feature(
            target_output.hidden_states, draft.target_layer_ids
        )[:, : acceptance_length + 1, :]
        acceptance_lengths.append(acceptance_length)
        advance_lengths.append(acceptance_length + 1)

        if stop_token_ids and _contains_stop(
            output_ids[:, num_input_tokens : start + 1], stop_token_ids
        ):
            break

    output_ids = output_ids[:, : min(start + 1, max_length)]
    output_ids = _truncate_at_stop(output_ids, num_input_tokens, stop_token_ids)
    total_decode_time = _device_time(target.device) - decode_start
    num_steps = len(acceptance_lengths)
    accepted_draft_tokens = sum(acceptance_lengths)
    proposed_draft_tokens = num_steps * (block_size - 1)
    stats = DFlashBaseGenerationStats(
        acceptance_lengths=acceptance_lengths,
        advance_lengths=advance_lengths,
        num_steps=num_steps,
        accepted_draft_tokens=accepted_draft_tokens,
        proposed_draft_tokens=proposed_draft_tokens,
        acceptance_rate=(
            accepted_draft_tokens / proposed_draft_tokens
            if proposed_draft_tokens
            else 0.0
        ),
        avg_acceptance_length=(
            accepted_draft_tokens / num_steps if num_steps else 0.0
        ),
        avg_advance_length=(
            sum(advance_lengths) / num_steps if num_steps else 0.0
        ),
        target_forward_count=target_forward_count,
    )
    num_output_tokens = int(output_ids.shape[1] - num_input_tokens)
    return DFlashBaseGenerationResult(
        output_ids=output_ids.cpu(),
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        stats=stats,
        time_to_first_token=time_to_first_token,
        time_per_output_token=total_decode_time / max(num_output_tokens, 1),
        total_decode_time=total_decode_time,
    )


def _target_embeddings(target: Any, input_ids: torch.Tensor) -> torch.Tensor:
    target_model = getattr(target.model, "language_model", target.model)
    return target_model.embed_tokens(input_ids)


def _contains_stop(output_ids: torch.Tensor, stop_token_ids: list[int]) -> bool:
    stops = torch.tensor(stop_token_ids, device=output_ids.device)
    return bool(torch.isin(output_ids, stops).any().item())


def _truncate_at_stop(
    output_ids: torch.Tensor,
    num_input_tokens: int,
    stop_token_ids: list[int] | None,
) -> torch.Tensor:
    if not stop_token_ids:
        return output_ids
    stops = torch.tensor(stop_token_ids, device=output_ids.device)
    indices = torch.isin(output_ids[0, num_input_tokens:], stops).nonzero(
        as_tuple=True
    )[0]
    if indices.numel() == 0:
        return output_ids
    return output_ids[:, : num_input_tokens + int(indices[0].item()) + 1]


def _device_time(device: Any) -> float:
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


__all__ = [
    "DFlashBaseGenerationResult",
    "DFlashBaseGenerationStats",
    "dflash_base_generate",
]
