"""Train DFlash from prepared hidden-state data."""

from __future__ import annotations

import argparse
import os

from rexspec.train.dflash import DEFAULT_TARGET_MODEL, TrainDFlashArgs, train_dflash


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3 DFlash.")
    parser.add_argument("--data-dir", default="cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden", help="Path produced by scripts/extract_hidden_states.py.")
    parser.add_argument(
        "--dflash-variant",
        choices=["dflash", "dflash_base"],
        default="dflash",
        help="Keep the current research implementation or use the isolated official-contract base.",
    )
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--output-dir", default="outputs/train/dflash_qwen3_8b_open_perfectblend")
    parser.add_argument("--training-mode", choices=["offline", "online-vllm"], default="offline")
    parser.add_argument("--tokenized", help="Path to tokenized.arrow. Required for --training-mode online-vllm.")
    parser.add_argument("--vllm-endpoint", default="http://localhost:8000/v1")
    parser.add_argument("--vllm-model")
    parser.add_argument("--hidden-states-dir")
    parser.add_argument("--include-verifier-last-layer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--on-generate", choices=["cache", "delete"], default="delete")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--num-draft-layers", type=int)
    parser.add_argument("--target-layer-ids", type=_parse_target_layer_ids)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--mask-token-id", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--max-anchors", type=int, default=4)
    parser.add_argument("--dflash-decay-gamma", type=float, default=4.0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed-zero2", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--wandb-resume", choices=["allow", "must", "never"], default="allow")
    parser.add_argument("--resume", dest="resume_from", help="Checkpoint dir to resume draft weights (and optimizer/step if available) from.")
    # Accepted for launcher compatibility (deepspeed passes --local_rank).
    # torchrun communicates rank/world_size via environment variables instead.
    parser.add_argument("--local_rank", "--local-rank", type=int, default=None, dest="local_rank")
    args = parser.parse_args()
    if args.num_draft_layers is None:
        args.num_draft_layers = 5 if args.dflash_variant == "dflash_base" else 6
    if args.mask_token_id is None:
        args.mask_token_id = 151669 if args.dflash_variant == "dflash_base" else 151643
    if args.dflash_variant == "dflash_base" and args.target_layer_ids is None:
        args.target_layer_ids = [1, 9, 17, 25, 33]

    if args.local_rank is not None and "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    output = train_dflash(
        TrainDFlashArgs(
            cache_dir=args.data_dir,
            dflash_variant=args.dflash_variant,
            target_model=args.target_model,
            output_dir=args.output_dir,
            training_mode=args.training_mode,
            tokenized=args.tokenized,
            vllm_endpoint=args.vllm_endpoint,
            vllm_model=args.vllm_model,
            hidden_states_dir=args.hidden_states_dir,
            include_verifier_last_layer=args.include_verifier_last_layer,
            on_generate=args.on_generate,
            request_timeout=args.request_timeout,
            max_retries=args.max_retries,
            prefetch_depth=args.prefetch_depth,
            num_draft_layers=args.num_draft_layers,
            target_layer_ids=args.target_layer_ids,
            block_size=args.block_size,
            mask_token_id=args.mask_token_id,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            save_every=args.save_every,
            rollout_steps=args.rollout_steps,
            max_anchors=args.max_anchors,
            dflash_decay_gamma=args.dflash_decay_gamma,
            dtype=args.dtype,
            device=args.device,
            seed=args.seed,
            deepspeed_zero2=args.deepspeed_zero2,
            log_every=args.log_every,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_run_id=args.wandb_run_id,
            wandb_resume=args.wandb_resume,
            resume_from=args.resume_from,
        )
    )
    print(output)


def _parse_target_layer_ids(value: str) -> list[int]:
    try:
        layer_ids = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--target-layer-ids must be comma-separated integers.") from exc
    if not layer_ids:
        raise argparse.ArgumentTypeError("--target-layer-ids cannot be empty.")
    return layer_ids


if __name__ == "__main__":
    main()
