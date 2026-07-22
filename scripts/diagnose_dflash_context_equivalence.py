#!/usr/bin/env python
"""Compare DFlash draft logits under training-style and inference-style context.

The diagnostic checks whether the current Transformers inference path is
equivalent to training's full-context draft forward for one anchor position.
It also isolates the "anchor hidden" question:

- full_ctx: target hidden contains positions 0..anchor, matching training.
- no_anchor_ctx: target hidden contains positions 0..anchor-1.
- cache_prefix: draft KV cache is prefilled with positions 0..anchor-1, then
  the current block is evaluated through the cache path.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

from rexspec.models.dflash.base import extract_context_feature
from rexspec.models.dflash.qwen3 import DFlashDraftModel


@dataclass(slots=True)
class Comparison:
    max_abs: float
    mean_abs: float
    top1_match: int
    num_positions: int
    left_top1: list[int]
    right_top1: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("--prompt", default="Question: What is 17 + 25?\nAnswer:")
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument(
        "--anchor-offset",
        type=int,
        default=0,
        help="Generated-token offset for the anchor. 0 means the first generated token.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


@torch.no_grad()
def greedy_extend(target, input_ids: torch.Tensor, num_new_tokens: int) -> torch.Tensor:
    output_ids = input_ids
    for _ in range(num_new_tokens):
        output = target(output_ids, use_cache=False, logits_to_keep=1)
        next_token = torch.argmax(output.logits[:, -1:, :], dim=-1)
        output_ids = torch.cat([output_ids, next_token], dim=1)
    return output_ids


def build_block(
    committed_ids: torch.Tensor,
    *,
    anchor: int,
    block_size: int,
    mask_token_id: int,
) -> torch.Tensor:
    block = torch.full(
        (committed_ids.shape[0], block_size),
        fill_value=mask_token_id,
        dtype=committed_ids.dtype,
        device=committed_ids.device,
    )
    block[:, 0] = committed_ids[:, anchor]
    return block


def embed_tokens(target, ids: torch.Tensor) -> torch.Tensor:
    model = getattr(target.model, "language_model", target.model)
    return model.embed_tokens(ids)


@torch.no_grad()
def draft_logits_no_cache(
    *,
    draft,
    target,
    target_hidden: torch.Tensor,
    block_ids: torch.Tensor,
    anchor: int,
    block_size: int,
) -> torch.Tensor:
    ctx_len = target_hidden.shape[1]
    pos_ctx = torch.arange(ctx_len, dtype=torch.long, device=block_ids.device)
    pos_draft = torch.arange(anchor, anchor + block_size, dtype=torch.long, device=block_ids.device)
    position_ids = torch.cat([pos_ctx, pos_draft]).unsqueeze(0)
    hidden = draft(
        target_hidden=target_hidden,
        noise_embedding=embed_tokens(target, block_ids),
        position_ids=position_ids,
        use_cache=False,
        is_causal=False,
    )
    return target.lm_head(hidden[:, -block_size + 1 :, :])


@torch.no_grad()
def draft_logits_cache_prefix(
    *,
    draft,
    target,
    full_target_hidden: torch.Tensor,
    block_ids: torch.Tensor,
    anchor: int,
    block_size: int,
) -> torch.Tensor:
    cache = DynamicCache()
    noise_embedding = embed_tokens(target, block_ids)

    prefix_hidden = full_target_hidden[:, :anchor, :]
    pos_prefix = torch.arange(anchor, dtype=torch.long, device=block_ids.device)
    pos_draft = torch.arange(anchor, anchor + block_size, dtype=torch.long, device=block_ids.device)
    prefill_position_ids = torch.cat([pos_prefix, pos_draft]).unsqueeze(0)
    draft(
        target_hidden=prefix_hidden,
        noise_embedding=noise_embedding,
        position_ids=prefill_position_ids,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    cache.crop(anchor)

    empty_hidden = full_target_hidden[:, :0, :]
    current_position_ids = pos_draft.unsqueeze(0)
    hidden = draft(
        target_hidden=empty_hidden,
        noise_embedding=noise_embedding,
        position_ids=current_position_ids,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    return target.lm_head(hidden[:, -block_size + 1 :, :])


@torch.no_grad()
def draft_logits_cache_with_anchor(
    *,
    draft,
    target,
    full_target_hidden: torch.Tensor,
    block_ids: torch.Tensor,
    anchor: int,
    block_size: int,
) -> torch.Tensor:
    cache = DynamicCache()
    noise_embedding = embed_tokens(target, block_ids)

    prefix_hidden = full_target_hidden[:, :anchor, :]
    pos_prefix = torch.arange(anchor, dtype=torch.long, device=block_ids.device)
    pos_draft = torch.arange(anchor, anchor + block_size, dtype=torch.long, device=block_ids.device)
    prefill_position_ids = torch.cat([pos_prefix, pos_draft]).unsqueeze(0)
    draft(
        target_hidden=prefix_hidden,
        noise_embedding=noise_embedding,
        position_ids=prefill_position_ids,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    cache.crop(anchor)

    anchor_hidden = full_target_hidden[:, anchor : anchor + 1, :]
    current_position_ids = torch.cat(
        [
            torch.arange(anchor, anchor + 1, dtype=torch.long, device=block_ids.device),
            pos_draft,
        ],
    ).unsqueeze(0)
    hidden = draft(
        target_hidden=anchor_hidden,
        noise_embedding=noise_embedding,
        position_ids=current_position_ids,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    return target.lm_head(hidden[:, -block_size + 1 :, :])


def compare(left: torch.Tensor, right: torch.Tensor) -> Comparison:
    left_f = left.float()
    right_f = right.float()
    diff = (left_f - right_f).abs()
    left_top1 = torch.argmax(left_f, dim=-1)
    right_top1 = torch.argmax(right_f, dim=-1)
    return Comparison(
        max_abs=float(diff.max().item()),
        mean_abs=float(diff.mean().item()),
        top1_match=int((left_top1 == right_top1).sum().item()),
        num_positions=int(left_top1.numel()),
        left_top1=left_top1[0].tolist(),
        right_top1=right_top1[0].tolist(),
    )


def main() -> None:
    args = parse_args()
    dtype = resolve_dtype(args.dtype)
    model_kwargs = {"trust_remote_code": args.trust_remote_code, "torch_dtype": dtype}

    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=args.trust_remote_code)
    target_config = AutoConfig.from_pretrained(args.target_model, trust_remote_code=args.trust_remote_code)
    target_cls = AutoModelForCausalLM
    if getattr(target_config, "architectures", None) and "Qwen3_5MoeForConditionalGeneration" in target_config.architectures:
        from transformers import AutoModelForImageTextToText

        target_cls = AutoModelForImageTextToText

    target = target_cls.from_pretrained(args.target_model, **model_kwargs).to(args.device).eval()
    draft = DFlashDraftModel.from_pretrained(
        args.draft_model, **model_kwargs
    ).to(args.device).eval()

    block_size = args.block_size or int(draft.block_size)
    mask_token_id = draft.mask_token_id or getattr(draft.config, "dflash_config", {}).get("mask_token_id")
    if mask_token_id is None:
        raise ValueError("draft must expose mask_token_id or config.dflash_config['mask_token_id'].")

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(args.device)
    committed_ids = greedy_extend(target, input_ids, args.anchor_offset + 1)
    anchor = input_ids.shape[1] + args.anchor_offset

    output = target(committed_ids, use_cache=False, output_hidden_states=True)
    full_target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)
    block_ids = build_block(
        committed_ids,
        anchor=anchor,
        block_size=block_size,
        mask_token_id=int(mask_token_id),
    )

    full_ctx_logits = draft_logits_no_cache(
        draft=draft,
        target=target,
        target_hidden=full_target_hidden[:, : anchor + 1, :],
        block_ids=block_ids,
        anchor=anchor,
        block_size=block_size,
    )
    no_anchor_logits = draft_logits_no_cache(
        draft=draft,
        target=target,
        target_hidden=full_target_hidden[:, :anchor, :],
        block_ids=block_ids,
        anchor=anchor,
        block_size=block_size,
    )
    cache_prefix_logits = draft_logits_cache_prefix(
        draft=draft,
        target=target,
        full_target_hidden=full_target_hidden,
        block_ids=block_ids,
        anchor=anchor,
        block_size=block_size,
    )
    cache_with_anchor_logits = draft_logits_cache_with_anchor(
        draft=draft,
        target=target,
        full_target_hidden=full_target_hidden,
        block_ids=block_ids,
        anchor=anchor,
        block_size=block_size,
    )

    result = {
        "prompt_len": input_ids.shape[1],
        "anchor": anchor,
        "anchor_offset": args.anchor_offset,
        "block_size": block_size,
        "anchor_token_id": int(committed_ids[0, anchor].item()),
        "anchor_token": tokenizer.decode(committed_ids[0, anchor : anchor + 1]),
        "comparisons": {
            "full_ctx_vs_no_anchor": asdict(compare(full_ctx_logits, no_anchor_logits)),
            "no_anchor_vs_cache_prefix": asdict(compare(no_anchor_logits, cache_prefix_logits)),
            "full_ctx_vs_cache_prefix": asdict(compare(full_ctx_logits, cache_prefix_logits)),
            "full_ctx_vs_cache_with_anchor": asdict(compare(full_ctx_logits, cache_with_anchor_logits)),
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
