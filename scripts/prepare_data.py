"""Prepare tokenized data for offline DFlash training."""

from __future__ import annotations

import argparse

from rexspec.data.dflash import DEFAULT_DATASET, DEFAULT_TARGET_MODEL, PrepareDataArgs, prepare_dflash_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize ShareGPT-style data to Arrow.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--output-dir", default="cache/train/dflash/qwen3_8b_open_perfectblend")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    output = prepare_dflash_data(
        PrepareDataArgs(
            dataset=args.dataset,
            split=args.split,
            tokenizer=args.tokenizer,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
            max_length=args.max_length,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
        )
    )
    print(output)


if __name__ == "__main__":
    main()
