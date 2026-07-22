"""Standalone Qwen3.5-MoE DFlash verifier.

This module is intentionally separate from the generic Qwen3 DFlash path.  The
Qwen3.5-MoE target mixes full attention with linear attention, so its hybrid
cache may contain state that cannot be safely rolled back with ordinary KV-cache
cropping.  The verifier below only advances the target cache with committed
tokens and verifies draft proposals one token at a time.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from rexspec.models.dflash.base import extract_context_feature, sample
from rexspec.models.dflash.qwen3 import DFlashDraftModel


DEFAULT_TARGET = "/data/models/llm/Qwen3.5-35B-A3B"
DEFAULT_DRAFT = "/data/models/llm/Qwen3.5-35B-A3B-DFlash"


@dataclass(slots=True)
class Qwen35MoeDFlashStats:
    """Token acceptance metrics for the standalone verifier."""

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
class Qwen35MoeDFlashResult:
    """Generation output returned by `dflash_generate_qwen35_moe`."""

    output_ids: torch.Tensor
    num_input_tokens: int
    num_output_tokens: int
    stats: Qwen35MoeDFlashStats
    text: str | None = None
    time_to_first_token: float | None = None
    total_decode_time: float | None = None
    time_per_output_token: float | None = None


@dataclass(slots=True)
class VerifyBlockResult:
    """Committed output from one target verification block."""

    next_anchor: int | None
    accepted_draft_tokens: int
    committed_hidden: torch.Tensor
    stopped: bool = False


class Qwen35MoeTargetVerifier:
    """Target-side verifier that never rolls back qwen3_5_moe hybrid cache."""

    def __init__(
        self,
        target: torch.nn.Module,
        *,
        target_layer_ids: list[int],
        temperature: float = 0.0,
        stop_token_ids: list[int] | None = None,
    ) -> None:
        self.target = target
        self.target_layer_ids = target_layer_ids
        self.temperature = temperature
        self.stop_token_ids = set(stop_token_ids or [])
        self.past_key_values = None
        self.prompt_length = 0
        self.committed_length = 0
        self.device = target.device
        self.target_forward_count = 0

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> tuple[int, torch.Tensor]:
        """Prefill the target cache with the prompt and return the first token."""

        self.prompt_length = int(input_ids.shape[1])
        self.committed_length = self.prompt_length
        position_ids = torch.arange(self.committed_length, device=input_ids.device).unsqueeze(0)
        cache_position = torch.arange(self.committed_length, device=input_ids.device)
        output = self._target_forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=None,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        self.past_key_values = output.past_key_values
        next_token = int(sample(output.logits, self.temperature)[0, -1].item())
        target_hidden = extract_context_feature(output.hidden_states, self.target_layer_ids)
        return next_token, target_hidden

    @torch.inference_mode()
    def verify(
        self,
        *,
        anchor_token: int,
        proposed_tokens: list[int],
        output_tokens: list[int],
        max_total_tokens: int,
    ) -> VerifyBlockResult:
        """Verify a draft block token by token.

        `output_tokens` contains the prompt plus the pending anchor at
        `self.committed_length`.  This method mutates it in-place by appending
        accepted draft tokens or the target posterior token.
        """

        current_token = anchor_token
        accepted = 0
        committed_hidden_pieces: list[torch.Tensor] = []

        for proposal_index, proposed_token in enumerate(proposed_tokens):
            next_token, hidden_piece = self._commit_token(current_token)
            committed_hidden_pieces.append(hidden_piece)

            if self._should_stop(current_token) or len(output_tokens) >= max_total_tokens:
                return VerifyBlockResult(
                    next_anchor=None,
                    accepted_draft_tokens=accepted,
                    committed_hidden=torch.cat(committed_hidden_pieces, dim=1),
                    stopped=True,
                )

            if proposed_token != next_token:
                self._append_or_set(output_tokens, next_token)
                return VerifyBlockResult(
                    next_anchor=next_token,
                    accepted_draft_tokens=accepted,
                    committed_hidden=torch.cat(committed_hidden_pieces, dim=1),
                    stopped=self._should_stop(next_token),
                )

            accepted += 1
            self._append_or_set(output_tokens, proposed_token)
            current_token = proposed_token

            if proposal_index == len(proposed_tokens) - 1:
                next_token, hidden_piece = self._commit_token(current_token)
                committed_hidden_pieces.append(hidden_piece)
                if len(output_tokens) < max_total_tokens:
                    self._append_or_set(output_tokens, next_token)
                return VerifyBlockResult(
                    next_anchor=next_token,
                    accepted_draft_tokens=accepted,
                    committed_hidden=torch.cat(committed_hidden_pieces, dim=1),
                    stopped=self._should_stop(next_token),
                )

        next_token, hidden_piece = self._commit_token(current_token)
        committed_hidden_pieces.append(hidden_piece)
        if len(output_tokens) < max_total_tokens:
            self._append_or_set(output_tokens, next_token)
        return VerifyBlockResult(
            next_anchor=next_token,
            accepted_draft_tokens=accepted,
            committed_hidden=torch.cat(committed_hidden_pieces, dim=1),
            stopped=self._should_stop(next_token),
        )

    def _commit_token(self, token_id: int) -> tuple[int, torch.Tensor]:
        """Append one committed token to the target cache and return posterior."""

        input_ids = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[self.committed_length]], dtype=torch.long, device=self.device)
        cache_position = torch.tensor([self.committed_length], dtype=torch.long, device=self.device)
        output = self._target_forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=self.past_key_values,
            output_hidden_states=True,
        )
        self.past_key_values = output.past_key_values
        self.committed_length += 1
        next_token = int(sample(output.logits, self.temperature)[0, -1].item())
        hidden_piece = extract_context_feature(output.hidden_states, self.target_layer_ids)
        return next_token, hidden_piece

    def _target_forward(self, **kwargs):
        self.target_forward_count += 1
        common_kwargs = {
            "use_cache": True,
            **kwargs,
        }
        try:
            return self.target(**common_kwargs)
        except TypeError as exc:
            if "cache_position" not in str(exc):
                raise
            common_kwargs.pop("cache_position", None)
            return self.target(**common_kwargs)

    def _append_or_set(self, output_tokens: list[int], token_id: int) -> None:
        if len(output_tokens) == self.committed_length:
            output_tokens.append(int(token_id))
        else:
            output_tokens[self.committed_length] = int(token_id)

    def _should_stop(self, token_id: int | None) -> bool:
        return token_id is not None and token_id in self.stop_token_ids


@torch.inference_mode()
def dflash_generate_qwen35_moe(
    *,
    target: torch.nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    block_size: int | None = None,
    stop_token_ids: list[int] | None = None,
    tokenizer: Any | None = None,
) -> Qwen35MoeDFlashResult:
    """Generate with DFlash draft proposals and committed-token target verify."""

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1.")
    block_size = int(block_size or getattr(draft, "block_size", 0))
    if block_size < 2:
        raise ValueError("DFlash generation requires block_size >= 2.")
    mask_token_id = getattr(draft, "mask_token_id", None) or getattr(draft.config, "dflash_config", {}).get("mask_token_id")
    if mask_token_id is None:
        raise ValueError("draft must expose mask_token_id or config.dflash_config['mask_token_id'].")

    device = target.device
    input_ids = input_ids.to(device)
    num_input_tokens = int(input_ids.shape[1])
    verifier = Qwen35MoeTargetVerifier(
        target,
        target_layer_ids=list(draft.target_layer_ids),
        temperature=temperature,
        stop_token_ids=stop_token_ids,
    )

    prefill_start = _cuda_time(device)
    first_token, target_hidden = verifier.prefill(input_ids)
    output_tokens = input_ids[0].tolist()
    output_tokens.append(first_token)
    time_to_first_token = _cuda_time(device) - prefill_start

    if first_token in set(stop_token_ids or []) or max_new_tokens == 1:
        return _build_result(
            output_tokens=output_tokens,
            num_input_tokens=num_input_tokens,
            stats=Qwen35MoeDFlashStats(
                target_forward_count=verifier.target_forward_count
            ),
            tokenizer=tokenizer,
            time_to_first_token=time_to_first_token,
            decode_start=None,
        )

    text_model = getattr(target.model, "language_model", target.model)
    draft_cache = DynamicCache()
    acceptance_lengths: list[int] = []
    advance_lengths: list[int] = []
    decode_start = _cuda_time(device)

    while len(output_tokens) - num_input_tokens < max_new_tokens:
        anchor_token = output_tokens[verifier.committed_length]
        remaining = max_new_tokens - (len(output_tokens) - num_input_tokens)
        current_block_size = min(block_size, remaining + 1)
        if current_block_size < 2:
            break

        block_ids = torch.full(
            (1, current_block_size),
            fill_value=int(mask_token_id),
            dtype=torch.long,
            device=device,
        )
        block_ids[0, 0] = int(anchor_token)
        noise_embedding = text_model.embed_tokens(block_ids)
        end_position = verifier.committed_length + current_block_size
        draft_position_ids = torch.arange(
            draft_cache.get_seq_length(),
            end_position,
            device=device,
            dtype=torch.long,
        ).unsqueeze(0)
        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids,
            past_key_values=draft_cache,
            use_cache=True,
            is_causal=False,
        )
        draft_logits = target.lm_head(draft_hidden[:, -current_block_size + 1 :, :])
        draft_cache.crop(verifier.committed_length)
        proposed_tokens = sample(draft_logits, temperature)[0].tolist()

        verify_result = verifier.verify(
            anchor_token=int(anchor_token),
            proposed_tokens=[int(token) for token in proposed_tokens],
            output_tokens=output_tokens,
            max_total_tokens=num_input_tokens + max_new_tokens,
        )
        target_hidden = verify_result.committed_hidden
        acceptance_lengths.append(verify_result.accepted_draft_tokens)
        advance_lengths.append(verify_result.accepted_draft_tokens + 1)

        if verify_result.stopped or len(output_tokens) - num_input_tokens >= max_new_tokens:
            break

    stats = _make_stats(
        acceptance_lengths,
        advance_lengths,
        block_size=block_size,
        target_forward_count=verifier.target_forward_count,
    )
    return _build_result(
        output_tokens=output_tokens[: num_input_tokens + max_new_tokens],
        num_input_tokens=num_input_tokens,
        stats=stats,
        tokenizer=tokenizer,
        time_to_first_token=time_to_first_token,
        decode_start=decode_start,
    )


@torch.inference_mode()
def greedy_target_generate_ar(
    *,
    target: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Greedy target-only AR generation using the same cache discipline."""

    if max_new_tokens < 1:
        return input_ids
    device = target.device
    input_ids = input_ids.to(device)
    prompt_len = int(input_ids.shape[1])
    position_ids = torch.arange(prompt_len, device=device).unsqueeze(0)
    cache_position = torch.arange(prompt_len, device=device)
    output = target(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_position=cache_position,
        past_key_values=None,
        use_cache=True,
        logits_to_keep=1,
    )
    past_key_values = output.past_key_values
    next_token = int(sample(output.logits, temperature)[0, -1].item())
    output_tokens = input_ids[0].tolist() + [next_token]

    committed_length = prompt_len
    while len(output_tokens) - prompt_len < max_new_tokens:
        token_id = output_tokens[committed_length]
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        position = torch.tensor([[committed_length]], dtype=torch.long, device=device)
        cache_pos = torch.tensor([committed_length], dtype=torch.long, device=device)
        output = target(
            input_ids=token,
            position_ids=position,
            cache_position=cache_pos,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = output.past_key_values
        committed_length += 1
        if len(output_tokens) - prompt_len < max_new_tokens:
            output_tokens.append(int(sample(output.logits, temperature)[0, -1].item()))

    return torch.tensor([output_tokens[: prompt_len + max_new_tokens]], dtype=torch.long, device=device)


def load_qwen35_moe_models(
    *,
    target_path: str,
    draft_path: str,
    device: str,
    dtype: str,
    attn_implementation: str | None = None,
):
    """Load tokenizer, Qwen3.5-MoE target, and Qwen3 DFlash draft."""

    torch_dtype = _torch_dtype(dtype)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "trust_remote_code": True,
    }
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    tokenizer = AutoTokenizer.from_pretrained(target_path, trust_remote_code=True)
    target_cfg = AutoConfig.from_pretrained(target_path, trust_remote_code=True)
    target_arch = (target_cfg.architectures or [""])[0]
    target_cls = AutoModelForImageTextToText if target_arch.endswith("ConditionalGeneration") else AutoModelForCausalLM
    target = target_cls.from_pretrained(target_path, **model_kwargs).to(device).eval()
    draft = DFlashDraftModel.from_pretrained(draft_path, **model_kwargs).to(device).eval()
    return tokenizer, target, draft


def encode_prompt(tokenizer, prompt: str, *, enable_thinking: bool = False) -> torch.Tensor:
    """Encode a user prompt with the model chat template when available."""

    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    else:
        text = prompt
    return tokenizer.encode(text, return_tensors="pt")


def run_target_only_check(
    *,
    target: torch.nn.Module,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Compare custom AR target generation with Hugging Face `generate`."""

    ar_ids = greedy_target_generate_ar(target=target, input_ids=input_ids, max_new_tokens=max_new_tokens)
    generation_kwargs = {
        "input_ids": input_ids.to(target.device),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    stop_token_ids = _stop_token_ids(tokenizer)
    if stop_token_ids:
        generation_kwargs["eos_token_id"] = stop_token_ids
    generated_ids = target.generate(**generation_kwargs)
    ar_generated = ar_ids[0, input_ids.shape[1] :].tolist()
    hf_generated = generated_ids[0, input_ids.shape[1] : input_ids.shape[1] + len(ar_generated)].tolist()
    return {
        "match": ar_generated == hf_generated,
        "ar_generated": ar_generated,
        "hf_generated": hf_generated,
        "ar_text": tokenizer.decode(ar_generated, skip_special_tokens=True),
        "hf_text": tokenizer.decode(hf_generated, skip_special_tokens=True),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Qwen3.5-MoE target model path")
    parser.add_argument("--draft", default=DEFAULT_DRAFT, help="Qwen3.5-MoE DFlash draft model path")
    parser.add_argument("--prompt", required=True, help="Prompt to run")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--target-only-check", action="store_true")
    parser.add_argument("--check-tokens", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer, target, draft = load_qwen35_moe_models(
        target_path=args.target,
        draft_path=args.draft,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )
    input_ids = encode_prompt(tokenizer, args.prompt, enable_thinking=args.enable_thinking).to(target.device)

    if args.target_only_check:
        check = run_target_only_check(
            target=target,
            tokenizer=tokenizer,
            input_ids=input_ids,
            max_new_tokens=args.check_tokens,
        )
        print("=== Target-only check ===")
        print(json.dumps(check, indent=2, ensure_ascii=False))
        if not check["match"]:
            raise SystemExit("Target-only AR path does not match target.generate; aborting DFlash run.")

    started_at = _cuda_time(target.device)
    result = dflash_generate_qwen35_moe(
        target=target,
        draft=draft,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        block_size=args.block_size,
        stop_token_ids=_stop_token_ids(tokenizer),
        tokenizer=tokenizer,
    )
    elapsed = _cuda_time(target.device) - started_at
    payload = {
        "text": result.text,
        "num_input_tokens": result.num_input_tokens,
        "num_output_tokens": result.num_output_tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_second": result.num_output_tokens / elapsed if elapsed > 0 else 0.0,
        "time_to_first_token": result.time_to_first_token,
        "time_per_output_token": result.time_per_output_token,
        "stats": asdict(result.stats),
        "output_token_ids": result.output_ids[0, result.num_input_tokens :].tolist(),
    }
    print("=== Qwen3.5-MoE DFlash ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _make_stats(
    acceptance_lengths: list[int],
    advance_lengths: list[int],
    *,
    block_size: int,
    target_forward_count: int,
) -> Qwen35MoeDFlashStats:
    num_steps = len(acceptance_lengths)
    accepted_draft_tokens = sum(acceptance_lengths)
    proposed_draft_tokens = num_steps * (block_size - 1)
    return Qwen35MoeDFlashStats(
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
            1.0 + accepted_draft_tokens / num_steps if num_steps > 0 else 0.0
        ),
        avg_advance_length=sum(advance_lengths) / num_steps if num_steps > 0 else 0.0,
        target_forward_count=target_forward_count,
    )


def _build_result(
    *,
    output_tokens: list[int],
    num_input_tokens: int,
    stats: Qwen35MoeDFlashStats,
    tokenizer: Any | None,
    time_to_first_token: float | None,
    decode_start: float | None,
) -> Qwen35MoeDFlashResult:
    output_ids = torch.tensor([output_tokens], dtype=torch.long)
    num_output_tokens = int(output_ids.shape[1] - num_input_tokens)
    total_decode_time = None if decode_start is None else time.perf_counter() - decode_start
    generated_ids = output_tokens[num_input_tokens:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True) if tokenizer is not None else None
    return Qwen35MoeDFlashResult(
        output_ids=output_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        stats=stats,
        text=text,
        time_to_first_token=time_to_first_token,
        total_decode_time=total_decode_time,
        time_per_output_token=(
            total_decode_time / max(num_output_tokens, 1)
            if total_decode_time is not None
            else None
        ),
    )


def _torch_dtype(name: str) -> torch.dtype:
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if name in {"float16", "fp16"}:
        return torch.float16
    if name in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _stop_token_ids(tokenizer) -> list[int] | None:
    token_ids = []
    for token_id in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]:
        if isinstance(token_id, int) and token_id >= 0:
            token_ids.append(token_id)
    return sorted(set(token_ids)) or None


def _cuda_time(device) -> float:
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


__all__ = [
    "Qwen35MoeDFlashResult",
    "Qwen35MoeDFlashStats",
    "Qwen35MoeTargetVerifier",
    "dflash_generate_qwen35_moe",
    "greedy_target_generate_ar",
    "load_qwen35_moe_models",
]


if __name__ == "__main__":
    main()
