#!/usr/bin/env python
from __future__ import annotations

import argparse

import torch


from rexspec.models.dflash.qwen3 import Qwen3DFlashDraftModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test Qwen3 DFlash draft model.")
    parser.add_argument(
        "--draft-model",
        default="Qwen/Qwen3-8B-DFlash-b16",
        help="Path to the DFlash draft checkpoint.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--ctx-len", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=16)
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def main() -> None:
    args = parse_args()
    dtype = torch_dtype(args.dtype)

    print(f"Loading draft model: {args.draft_model}")
    draft = Qwen3DFlashDraftModel.from_pretrained(
        args.draft_model,
        dtype=dtype,
    ).to(args.device).eval()

    hidden_size = draft.config.hidden_size
    num_target_layers = len(draft.target_layer_ids)

    noise_embedding = torch.randn(
        1,
        args.block_size,
        hidden_size,
        device=draft.device,
        dtype=dtype,
    )
    target_hidden = torch.randn(
        1,
        args.ctx_len,
        num_target_layers * hidden_size,
        device=draft.device,
        dtype=dtype,
    )

    # DFlash rotary embedding expects positions for target context + draft block.
    position_ids = torch.arange(
        args.ctx_len + args.block_size,
        device=draft.device,
        dtype=torch.long,
    ).unsqueeze(0)

    with torch.inference_mode():
        hidden = draft(
            noise_embedding=noise_embedding,
            target_hidden=target_hidden,
            position_ids=position_ids,
            use_cache=False,
        )

    expected = (1, args.block_size, hidden_size)
    print(f"Output shape: {tuple(hidden.shape)}")
    print(f"Expected:     {expected}")

    if tuple(hidden.shape) != expected:
        raise SystemExit(f"shape mismatch: got {tuple(hidden.shape)}, expected {expected}")

    print("OK")


if __name__ == "__main__":
    main()
