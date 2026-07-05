"""Small helpers shared by local inference benchmark scripts."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


def torch_dtype(torch, name: str):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def build_prompt_ids(tokenizer, prompt: str, device: str):
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    return tokenizer(prompt, return_tensors="pt").input_ids.to(device)


def build_stop_token_ids(tokenizer) -> list[int] | None:
    token_ids = []
    for token_id in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]:
        if isinstance(token_id, int) and token_id >= 0:
            token_ids.append(token_id)
    if not token_ids:
        return None
    return sorted(set(token_ids))


def sync_if_cuda(torch, device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(torch, device: str, fn: Callable[[], Any]) -> tuple[Any, float]:
    sync_if_cuda(torch, device)
    start_time = time.perf_counter()
    result = fn()
    sync_if_cuda(torch, device)
    return result, time.perf_counter() - start_time


def speed_metrics(num_generated_tokens: int, elapsed_seconds: float) -> dict[str, float | int]:
    return {
        "generated_tokens": num_generated_tokens,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": (
            num_generated_tokens / elapsed_seconds
            if elapsed_seconds > 0
            else 0.0
        ),
    }


def print_prompt_output(tokenizer, prompt: str, generated_ids) -> None:
    print("\n=== Prompt ===")
    print(prompt)
    print("\n=== Output ===")
    print(tokenizer.decode(generated_ids, skip_special_tokens=True))


def print_speed(metrics: dict[str, float | int]) -> None:
    print("\n=== Speed ===")
    print(f"Generated tokens: {metrics['generated_tokens']}")
    print(f"Elapsed: {metrics['elapsed_seconds']:.3f} s")
    print(f"TPS: {metrics['tokens_per_second']:.2f} tokens/s")
