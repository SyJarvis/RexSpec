"""Train DFlash from prepared hidden-state data."""

from __future__ import annotations

import argparse

from rexspec.train.dflash import DEFAULT_TARGET_MODEL, TrainDFlashArgs, train_dflash


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3 DFlash from an offline hidden-state cache.")
    parser.add_argument("--data-dir", required=True, help="Path produced by scripts/extract_hidden_states.py.")
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--output-dir", default="outputs/train/dflash_qwen3_8b_open_perfectblend")
    parser.add_argument("--num-draft-layers", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--mask-token-id", type=int, default=151643)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--dflash-decay-gamma", type=float, default=4.0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed-zero2", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    args = parser.parse_args()

    output = train_dflash(
        TrainDFlashArgs(
            cache_dir=args.data_dir,
            target_model=args.target_model,
            output_dir=args.output_dir,
            num_draft_layers=args.num_draft_layers,
            block_size=args.block_size,
            mask_token_id=args.mask_token_id,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            save_every=args.save_every,
            rollout_steps=args.rollout_steps,
            dflash_decay_gamma=args.dflash_decay_gamma,
            dtype=args.dtype,
            device=args.device,
            seed=args.seed,
            deepspeed_zero2=args.deepspeed_zero2,
            log_every=args.log_every,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
        )
    )
    print(output)


if __name__ == "__main__":
    main()
