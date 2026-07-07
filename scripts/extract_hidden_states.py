"""Extract target hidden states for offline DFlash training."""

from __future__ import annotations

import argparse

from rexspec.data.dflash import DEFAULT_TARGET_MODEL, ExtractHiddenStatesArgs, extract_dflash_hidden_states


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache target hidden states for tokenized DFlash data.")
    parser.add_argument("--tokenized", required=True, help="Arrow file produced by scripts/prepare_data.py.")
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--output-dir", default="cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden")
    parser.add_argument("--backend", choices=["transformers", "sglang"], default="transformers")
    parser.add_argument("--num-draft-layers", type=int, default=6)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    output = extract_dflash_hidden_states(
        ExtractHiddenStatesArgs(
            tokenized=args.tokenized,
            target_model=args.target_model,
            output_dir=args.output_dir,
            backend=args.backend,
            num_draft_layers=args.num_draft_layers,
            dtype=args.dtype,
            device=args.device,
            max_samples=args.max_samples,
        )
    )
    print(output)


if __name__ == "__main__":
    main()
