"""Minimal offline DFlash trainer."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - allows CLI help without torch.
    torch = None

from rexspec.models.dflash.base import build_target_layer_ids


DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"


@dataclass(slots=True)
class TrainDFlashArgs:
    cache_dir: str
    dflash_variant: str = "dflash"
    target_model: str = DEFAULT_TARGET_MODEL
    output_dir: str = "outputs/train/dflash_qwen3_8b_open_perfectblend"
    training_mode: str = "offline"
    tokenized: str | None = None
    vllm_endpoint: str = "http://localhost:8000/v1"
    vllm_model: str | None = None
    hidden_states_dir: str | None = None
    include_verifier_last_layer: bool = True
    on_generate: str = "delete"
    request_timeout: float = 120.0
    max_retries: int = 3
    prefetch_depth: int = 2
    num_draft_layers: int = 6
    target_layer_ids: list[int] | None = None
    block_size: int = 16
    mask_token_id: int = 151643
    batch_size: int = 1
    epochs: float | None = 5.0
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int | None = None
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1
    save_every: int = 500
    rollout_steps: int = 4
    max_anchors: int = 4
    dflash_decay_gamma: float = 4.0
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 42
    trust_remote_code: bool = True
    deepspeed_zero2: bool = False
    log_every: int = 10
    wandb_project: str | None = None
    wandb_run_name: str | None = None
    wandb_run_id: str | None = None
    wandb_resume: str = "allow"
    resume_from: str | None = None


@dataclass(slots=True)
class _TrainerProgress:
    global_step: int = 0
    consumed_samples_by_rank: list[int] | None = None
    seen_samples_by_rank: list[int] | None = None
    wandb_run_id: str | None = None

    def consumed_samples(self, rank: int) -> int:
        return _rank_counter(self.consumed_samples_by_rank, rank)

    def seen_samples(self, rank: int) -> int:
        return _rank_counter(self.seen_samples_by_rank, rank)

    @property
    def global_seen_samples(self) -> int:
        return sum(self.seen_samples_by_rank or [])


@dataclass(slots=True)
class _DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    is_distributed: bool

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _init_distributed(args: TrainDFlashArgs, torch_module: Any) -> _DistributedContext:
    """Bootstrap torch.distributed from the launcher environment.

    Works with `torchrun` (DDP) and the `deepspeed` launcher. A single-process
    run (WORLD_SIZE unset or 1) keeps the original single-GPU behavior.
    """

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed:
        if args.deepspeed_zero2:
            try:
                import deepspeed
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError("DeepSpeed ZeRO-2 requires the `deepspeed` package.") from exc
            deepspeed.init_distributed()
        elif not torch_module.distributed.is_initialized():
            backend = "nccl" if torch_module.cuda.is_available() else "gloo"
            torch_module.distributed.init_process_group(backend=backend)
        if torch_module.cuda.is_available():
            torch_module.cuda.set_device(local_rank)
    return _DistributedContext(
        rank=rank,
        world_size=max(world_size, 1),
        local_rank=local_rank,
        is_distributed=is_distributed,
    )


def _barrier(torch_module: Any) -> None:
    dist = torch_module.distributed
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _cleanup_distributed(torch_module: Any, dist_ctx: _DistributedContext) -> None:
    if dist_ctx.is_distributed and torch_module.distributed.is_initialized():
        torch_module.distributed.destroy_process_group()


def _unwrap_model(model: Any) -> Any:
    """Return the underlying module for DDP / DeepSpeed wrapped models."""

    return getattr(model, "module", model)


def _reduce_step_stats(
    *,
    loss_sum: float,
    loss_count: int,
    seen_samples: int,
    step_anchors: int,
    torch_module: Any,
    dist_ctx: _DistributedContext,
    device: Any,
) -> tuple[float, float, float]:
    """All-reduce per-step scalars so rank0 logs global metrics.

    Must be called on every rank (collective), returns (mean_loss, global_seen,
    global_anchors).
    """

    if not dist_ctx.is_distributed:
        mean_loss = loss_sum / max(loss_count, 1)
        return mean_loss, float(seen_samples), float(step_anchors)
    stats = torch_module.tensor(
        [loss_sum, float(loss_count), float(seen_samples), float(step_anchors)],
        device=device,
        dtype=torch_module.float32,
    )
    torch_module.distributed.all_reduce(stats, op=torch_module.distributed.ReduceOp.SUM)
    total_loss, total_count, global_seen, global_anchors = stats.tolist()
    mean_loss = total_loss / max(total_count, 1.0)
    return mean_loss, global_seen, global_anchors


def _gather_rank_counters(
    consumed_samples: int,
    seen_samples: int,
    *,
    torch_module: Any,
    dist_ctx: _DistributedContext,
    device: Any,
) -> tuple[list[int], list[int]]:
    if not dist_ctx.is_distributed:
        return [consumed_samples], [seen_samples]
    local = torch_module.tensor(
        [consumed_samples, seen_samples],
        device=device,
        dtype=torch_module.long,
    )
    gathered = [torch_module.zeros_like(local) for _ in range(dist_ctx.world_size)]
    torch_module.distributed.all_gather(gathered, local)
    return (
        [int(item[0].item()) for item in gathered],
        [int(item[1].item()) for item in gathered],
    )


def _rank_counter(values: list[int] | None, rank: int) -> int:
    if not values:
        return 0
    if rank >= len(values):
        raise ValueError(f"Checkpoint has counters for {len(values)} ranks, but current rank is {rank}.")
    return int(values[rank])


def _sample_is_trainable(entry: dict[str, Any], block_size: int, rollout_steps: int) -> bool:
    """Predict whether _train_sample can produce a loss for this sample.

    Mirrors the length/anchor checks in _train_sample and _sample_anchor_positions
    so that every rank filters an identical set of samples up front. This keeps
    the per-rank micro-step loop in lockstep and avoids one rank skipping a
    backward while others do not (which would deadlock gradient sync).
    """

    input_ids = entry["input_ids"]
    prompt_len = int(entry["prompt_len"])
    seq_len = len(input_ids)
    if seq_len < block_size + 1:
        return False
    max_anchor = min(seq_len - rollout_steps - 1, seq_len - block_size)
    start = max(0, prompt_len - 1)
    for anchor in range(start, max_anchor + 1):
        if anchor + 1 >= prompt_len:
            return True
    return False


def _iter_rank_samples(
    index: list[dict[str, Any]],
    seed: int,
    dist_ctx: _DistributedContext,
    *,
    skip_samples: int = 0,
):
    """Yield this rank's disjoint slice of a deterministic per-epoch shuffle.

    All ranks build the same shuffled order (seeded by seed + epoch) and take a
    strided slice, so each sample belongs to exactly one rank per epoch. The
    generator loops forever across epochs; the training loop drives it by a fixed
    number of micro-steps, so uneven per-epoch shard sizes never desync ranks.
    """

    total = len(index)
    shard_size = len(range(dist_ctx.rank, total, dist_ctx.world_size))
    if shard_size == 0:
        raise ValueError(f"Rank {dist_ctx.rank} has no samples in a dataset of size {total}.")
    remaining_skip = max(skip_samples, 0)
    epoch = 0
    while True:
        if remaining_skip >= shard_size:
            remaining_skip -= shard_size
            epoch += 1
            continue
        order = list(range(total))
        random.Random(seed + epoch).shuffle(order)
        start = dist_ctx.rank + remaining_skip * dist_ctx.world_size
        for pos in range(start, total, dist_ctx.world_size):
            yield index[order[pos]]
        remaining_skip = 0
        epoch += 1


# A pre-filtered sample can still turn out untrainable at runtime (e.g. online
# vLLM returns fewer hidden states than tokens). Re-drawing the next sample keeps
# every rank issuing an identical sequence of real forward/backward collectives,
# so DDP / DeepSpeed gradient sync never deadlocks. The cap guards against an
# unexpected all-invalid stream instead of looping forever.
_MAX_INVALID_REDRAWS = 1000


def train_dflash(args: TrainDFlashArgs) -> Path:
    """Train a Qwen3 DFlash draft model from an offline target-hidden cache."""

    torch_module = _require_torch()
    try:
        from tqdm import tqdm
        from transformers import AutoConfig, AutoModelForCausalLM
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("DFlash training requires `transformers` and `tqdm`.") from exc

    if args.rollout_steps < 1:
        raise ValueError("rollout_steps must be >= 1.")
    if args.rollout_steps >= args.block_size:
        raise ValueError("rollout_steps must be smaller than block_size.")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("epochs must be > 0 when provided.")
    if args.training_mode not in {"offline", "online-vllm"}:
        raise ValueError("training_mode must be 'offline' or 'online-vllm'.")
    if args.on_generate not in {"cache", "delete"}:
        raise ValueError("on_generate must be 'cache' or 'delete'.")
    if args.prefetch_depth < 0:
        raise ValueError("prefetch_depth must be >= 0.")
    if args.wandb_resume not in {"allow", "must", "never"}:
        raise ValueError("wandb_resume must be one of: allow, must, never.")
    if args.dflash_variant not in {"dflash", "dflash_base"}:
        raise ValueError("dflash_variant must be 'dflash' or 'dflash_base'.")
    if args.training_mode == "online-vllm" and not args.include_verifier_last_layer:
        raise ValueError(
            "DFlash KL training requires verifier last hidden states. "
            "Start vLLM with launch_vllm.py default include-last-layer behavior, "
            "and do not pass --no-include-verifier-last-layer."
        )

    dist_ctx = _init_distributed(args, torch_module)
    # Same model seed across ranks keeps draft init identical; offset the Python
    # RNG per rank so anchor sampling differs while data sharding stays deterministic.
    random.seed(args.seed + dist_ctx.rank)
    torch_module.manual_seed(args.seed)
    if dist_ctx.is_distributed and torch_module.cuda.is_available():
        device = torch_module.device(f"cuda:{dist_ctx.local_rank}")
    else:
        device = torch_module.device(args.device)
    dtype = _torch_dtype(args.dtype)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"
    wandb_run = None
    cache_dir = Path(args.cache_dir)
    cache_manifest = _read_optional_json(cache_dir / "manifest.json") if args.training_mode == "offline" else {}

    target_config = AutoConfig.from_pretrained(args.target_model, trust_remote_code=args.trust_remote_code)
    num_target_layers = target_config.num_hidden_layers
    cached_layer_ids = cache_manifest.get("target_layer_ids")
    if cached_layer_ids is not None:
        cached_layer_ids = [int(layer_id) for layer_id in cached_layer_ids]
    if args.target_layer_ids is not None:
        target_layer_ids = args.target_layer_ids
    elif cached_layer_ids is not None:
        target_layer_ids = cached_layer_ids
    else:
        target_layer_ids = build_target_layer_ids(num_target_layers, args.num_draft_layers)

    # Frozen target provides input embeddings and the shared lm_head.
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    target.eval()
    target.requires_grad_(False)
    embed = target.get_input_embeddings()
    lm_head = target.get_output_embeddings()
    if lm_head is None:
        lm_head = target.lm_head

    draft_model_class = _resolve_draft_model_class(args.dflash_variant)
    draft_config = _build_draft_config(target_config, args, target_layer_ids)
    draft = draft_model_class(draft_config).to(device=device, dtype=dtype)
    if args.resume_from:
        _validate_resume_variant(args.resume_from, args.dflash_variant, AutoConfig)
        resumed = draft_model_class.from_pretrained(
            args.resume_from, torch_dtype=dtype
        ).to(device=device, dtype=dtype)
        draft.load_state_dict(resumed.state_dict())
        del resumed
        if dist_ctx.is_main:
            print(f"[resume] loaded draft weights from {args.resume_from}")

    source = _build_hidden_state_source(args, cache_dir, target_layer_ids)
    index = source.index
    if not index:
        raise ValueError("No training samples found.")
    if cached_layer_ids is not None and list(cached_layer_ids) != target_layer_ids:
        raise ValueError(
            f"Cache target_layer_ids={cached_layer_ids} does not match "
            f"training target_layer_ids={target_layer_ids}. "
            "Pass the same --target-layer-ids used for hidden-state extraction, "
            "or omit it to use the cache manifest."
        )
    index = [
        entry for entry in index if _sample_is_trainable(entry, args.block_size, args.rollout_steps)
    ]
    if not index:
        raise ValueError(
            "No trainable samples after filtering by block_size/rollout_steps. "
            "Lower --block-size or --rollout-steps, or provide longer sequences."
        )
    # Global batch spans all ranks, so steps_per_epoch / max_steps are identical
    # on every rank and gradient sync stays aligned.
    global_batch = max(args.batch_size, 1) * max(dist_ctx.world_size, 1)
    steps_per_epoch = math.ceil(len(index) / global_batch)
    if args.max_steps is None:
        if args.epochs is None:
            raise ValueError("Either max_steps or epochs must be provided.")
        args.max_steps = max(1, math.ceil(args.epochs * steps_per_epoch))
    if args.max_steps < 1:
        raise ValueError("max_steps must be >= 1.")

    if dist_ctx.is_main:
        train_config = asdict(args)
        train_config["target_layer_ids"] = target_layer_ids
        train_config["steps_per_epoch"] = steps_per_epoch
        train_config["world_size"] = dist_ctx.world_size
        (output_dir / "train_config.json").write_text(
            json.dumps(train_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    optimizer = torch_module.optim.AdamW(draft.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = _build_warmup_decay_scheduler(optimizer, args, torch_module)
    ds_engine = None
    if args.deepspeed_zero2:
        ds_engine, optimizer, scheduler = _init_deepspeed_zero2(draft, optimizer, scheduler, args)
        draft = ds_engine
    elif dist_ctx.is_distributed:
        device_ids = [dist_ctx.local_rank] if torch_module.cuda.is_available() else None
        output_device = dist_ctx.local_rank if torch_module.cuda.is_available() else None
        draft = torch_module.nn.parallel.DistributedDataParallel(
            draft,
            device_ids=device_ids,
            output_device=output_device,
        )
    max_anchors = args.max_anchors

    if dist_ctx.is_main:
        _print_train_summary(
            args=args,
            cache_dir=cache_dir,
            output_dir=output_dir,
            training_mode=args.training_mode,
            num_samples=len(index),
            steps_per_epoch=steps_per_epoch,
            target_layer_ids=target_layer_ids,
            num_target_layers=num_target_layers,
            dtype_name=args.dtype,
        )

    draft.train()
    progress_state = _TrainerProgress()
    if args.resume_from and ds_engine is None:
        progress_state = _restore_trainer_state(
            args.resume_from,
            optimizer,
            scheduler,
            batch_size=args.batch_size,
            world_size=dist_ctx.world_size,
            torch_module=torch_module,
            is_main=dist_ctx.is_main,
        )
    global_step = progress_state.global_step
    if dist_ctx.is_main and args.resume_from:
        _reconcile_train_log_for_resume(log_path, global_step)
    if progress_state.wandb_run_id and args.wandb_run_id is None:
        args.wandb_run_id = progress_state.wandb_run_id
    if dist_ctx.is_main:
        wandb_run = _init_wandb(args)
    optimizer.zero_grad(set_to_none=True)
    train_start = time.perf_counter()
    consumed_samples = progress_state.consumed_samples(dist_ctx.rank)
    seen_samples = progress_state.seen_samples(dist_ctx.rank)
    initial_global_seen = progress_state.global_seen_samples
    sample_iter = _iter_rank_samples(
        index,
        args.seed,
        dist_ctx,
        skip_samples=consumed_samples,
    )
    sample_loader = _TrainingSampleLoader(
        sample_iter,
        source,
        device=device,
        dtype=dtype,
        torch_module=torch_module,
        prefetch_depth=args.prefetch_depth if args.training_mode == "online-vllm" else 0,
    )

    # Drive the loop by a fixed count of optimizer steps, each preceded by
    # exactly batch_size micro-steps. Every rank runs the same number of
    # backward / optimizer calls, so gradient sync never deadlocks even when
    # per-rank shard sizes differ.
    progress = tqdm(
        total=args.max_steps, initial=global_step, desc="train", disable=not dist_ctx.is_main
    )
    try:
        while global_step < args.max_steps:
            step_losses: list[float] = []
            step_anchors = 0
            for _ in range(max(args.batch_size, 1)):
                # Re-draw until a sample yields a real forward/backward so all
                # ranks stay in lockstep on their gradient collectives.
                loss_val = None
                attempts = 0
                while loss_val is None:
                    prepared = next(sample_loader)
                    consumed_samples += 1
                    if prepared.fetch_error is not None:
                        print(
                            "[warn] skipping sample after hidden-state fetch failure: "
                            f"{prepared.fetch_error}",
                            file=sys.stderr,
                        )
                    else:
                        loss_val = _train_sample(
                            prepared.entry,
                            prepared.shard,
                            draft,
                            embed,
                            lm_head,
                            args,
                            device,
                            dtype,
                            torch_module,
                            max_anchors,
                        )
                    attempts += 1
                    if loss_val is None and attempts >= _MAX_INVALID_REDRAWS:
                        raise RuntimeError(
                            "Exceeded re-draw limit while searching for a trainable "
                            "sample. Check that hidden states align with token counts."
                        )
                seen_samples += 1
                step_losses.append(loss_val["loss"])
                step_anchors += int(loss_val["anchors"])

            if ds_engine is not None:
                ds_engine.step()
            else:
                torch_module.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1
            progress.update(1)

            mean_loss, global_seen, global_anchors = _reduce_step_stats(
                loss_sum=sum(step_losses),
                loss_count=len(step_losses),
                seen_samples=seen_samples,
                step_anchors=step_anchors,
                torch_module=torch_module,
                dist_ctx=dist_ctx,
                device=device,
            )
            if dist_ctx.is_main:
                lr = _current_lr(optimizer)
                elapsed = time.perf_counter() - train_start
                metrics = {
                    "step": global_step,
                    "max_steps": args.max_steps,
                    "epoch": global_step / max(steps_per_epoch, 1),
                    "step_in_epoch": ((global_step - 1) % steps_per_epoch) + 1,
                    "steps_per_epoch": steps_per_epoch,
                    "loss": mean_loss,
                    "learning_rate": lr,
                    "samples": int(global_seen),
                    "anchors": int(global_anchors),
                    "world_size": dist_ctx.world_size,
                    "elapsed_sec": elapsed,
                    "samples_per_sec": (global_seen - initial_global_seen) / max(elapsed, 1e-8),
                    "rollout_steps": args.rollout_steps,
                    "dflash_decay_gamma": args.dflash_decay_gamma,
                }
                cuda_metrics = _cuda_memory_metrics(torch_module)
                if cuda_metrics:
                    metrics.update(cuda_metrics)
                _append_jsonl(log_path, metrics)
                if wandb_run is not None:
                    wandb_run.log(metrics, step=global_step)
                if global_step == 1 or global_step % args.log_every == 0:
                    progress.set_postfix(
                        epoch=f"{metrics['epoch']:.2f}",
                        loss=f"{mean_loss:.4f}",
                        lr=f"{lr:.2e}",
                    )
            if args.save_every > 0 and global_step % args.save_every == 0:
                consumed_by_rank, seen_by_rank = _gather_rank_counters(
                    consumed_samples,
                    seen_samples,
                    torch_module=torch_module,
                    dist_ctx=dist_ctx,
                    device=device,
                )
                _barrier(torch_module)
                if dist_ctx.is_main:
                    ckpt_dir = output_dir / f"checkpoint-{global_step:06d}"
                    _save_checkpoint(_unwrap_model(draft), draft_config, ckpt_dir)
                    if ds_engine is None:
                        _save_trainer_state(
                            ckpt_dir,
                            optimizer,
                            scheduler,
                            global_step,
                            torch_module,
                            consumed_samples_by_rank=consumed_by_rank,
                            seen_samples_by_rank=seen_by_rank,
                            wandb_run_id=getattr(wandb_run, "id", None),
                        )
                _barrier(torch_module)
    finally:
        sample_loader.close()
        progress.close()

    _barrier(torch_module)
    final_dir = output_dir / "final"
    if dist_ctx.is_main:
        _save_checkpoint(_unwrap_model(draft), draft_config, final_dir)
        if wandb_run is not None:
            wandb_run.finish()
        _print_train_done(
            final_dir=final_dir, global_step=global_step, elapsed_sec=time.perf_counter() - train_start
        )
    _barrier(torch_module)
    _cleanup_distributed(torch_module, dist_ctx)
    return final_dir


def _train_sample(
    entry: dict[str, Any],
    shard: dict[str, Any],
    draft: Any,
    embed: Any,
    lm_head: Any,
    args: TrainDFlashArgs,
    device: Any,
    dtype: Any,
    torch_module: Any,
    max_anchors: int,
) -> dict[str, float] | None:
    """Run all anchors of one sample, accumulating gradients. Returns the last anchor loss."""

    input_ids = entry["input_ids"]
    prompt_len = int(entry["prompt_len"])
    seq_len = len(input_ids)

    id_tensor = torch_module.tensor(input_ids, dtype=torch_module.long, device=device)
    hidden = shard["target_hidden"].to(device=device, dtype=dtype)
    verifier_last_hidden = shard["verifier_last_hidden"].to(device=device, dtype=dtype)
    signal_len = min(seq_len, int(hidden.shape[0]), int(verifier_last_hidden.shape[0]))
    if signal_len < args.block_size + 1:
        return None
    if signal_len != seq_len:
        seq_len = signal_len
        id_tensor = id_tensor[:signal_len]
        hidden = hidden[:signal_len]
        verifier_last_hidden = verifier_last_hidden[:signal_len]

    anchors = _sample_anchor_positions(prompt_len, seq_len, args.block_size, args.rollout_steps, max_anchors)
    if not anchors:
        return None

    losses: list[float] = []
    loss_fn = _resolve_block_loss(args.dflash_variant)
    for anchor in anchors:
        loss = loss_fn(
            id_tensor=id_tensor,
            target_hidden=hidden,
            verifier_last_hidden=verifier_last_hidden,
            anchor=anchor,
            draft=draft,
            embed=embed,
            lm_head=lm_head,
            args=args,
            device=device,
            torch_module=torch_module,
        )
        scaled_loss = loss / (args.batch_size * len(anchors))
        if hasattr(draft, "backward"):
            draft.backward(scaled_loss)
        else:
            scaled_loss.backward()
        losses.append(float(loss.detach().item()))
    return {"loss": sum(losses) / max(len(losses), 1), "anchors": float(len(anchors))}


def _sample_anchor_positions(
    prompt_len: int,
    seq_len: int,
    block_size: int,
    rollout_steps: int,
    max_anchors: int,
) -> list[int]:
    """Pick exactly ``max_anchors`` anchors whose rollout targets are inside the
    assistant span.

    Returning a constant count keeps every trainable sample producing the same
    number of backward calls, which is required so DDP / DeepSpeed ranks stay in
    lockstep on their gradient collectives. When there are fewer distinct
    candidates than ``max_anchors``, we pad by sampling with replacement.
    """

    candidates = []
    max_anchor = min(seq_len - rollout_steps - 1, seq_len - block_size)
    for anchor in range(max(0, prompt_len - 1), max_anchor + 1):
        if anchor + 1 >= prompt_len:
            candidates.append(anchor)
    if not candidates:
        return []
    if len(candidates) >= max_anchors:
        return random.sample(candidates, max_anchors)
    return random.choices(candidates, k=max_anchors)


def _dflash_block_kl(
    *,
    id_tensor: Any,
    target_hidden: Any,
    verifier_last_hidden: Any,
    anchor: int,
    draft: Any,
    embed: Any,
    lm_head: Any,
    args: TrainDFlashArgs,
    device: Any,
    torch_module: Any,
) -> Any:
    """Block-aligned DFlash KL loss for one anchor."""

    ctx_len = anchor + 1
    ctx_hidden = target_hidden[:ctx_len].unsqueeze(0)
    draft_ids = torch_module.full((args.block_size,), args.mask_token_id, dtype=torch_module.long, device=device)
    draft_ids[0] = id_tensor[anchor]

    pos_ctx = torch_module.arange(ctx_len, dtype=torch_module.long, device=device)
    pos_draft = torch_module.arange(anchor, anchor + args.block_size, dtype=torch_module.long, device=device)
    position_ids = torch_module.cat([pos_ctx, pos_draft]).unsqueeze(0)

    base_noise_embedding = embed(draft_ids).unsqueeze(0)
    train_steps = min(args.rollout_steps, args.block_size - 1, id_tensor.shape[0] - anchor - 1)
    if train_steps < 1:
        return torch_module.tensor(0.0, device=device)

    draft_hidden = draft(
        target_hidden=ctx_hidden,
        noise_embedding=base_noise_embedding,
        position_ids=position_ids,
        use_cache=False,
    )
    student_logits = lm_head(draft_hidden[:, 1 : train_steps + 1, :])
    teacher_logits = lm_head(verifier_last_hidden[anchor : anchor + train_steps].unsqueeze(0))
    elementwise_loss = _kl_divergence(student_logits, teacher_logits)
    positions = torch_module.arange(1, train_steps + 1, device=device, dtype=elementwise_loss.dtype)
    weights = torch_module.exp(-((positions - 1).clamp(min=0)) / args.dflash_decay_gamma)
    return (elementwise_loss * weights.unsqueeze(0)).sum() / weights.sum().clamp_min(1e-8)


def _kl_divergence(student_logits: Any, teacher_logits: Any) -> Any:
    torch_module = _require_torch()
    teacher_probs = torch_module.softmax(teacher_logits.float(), dim=-1)
    student_log_probs = torch_module.log_softmax(student_logits.float(), dim=-1)
    return torch_module.nn.functional.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
        log_target=False,
    ).sum(dim=-1)


def _build_warmup_decay_scheduler(optimizer: Any, args: TrainDFlashArgs, torch_module: Any) -> Any:
    def lr_lambda(step: int) -> float:
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return max(float(step + 1) / float(args.warmup_steps), 1e-8)
        decay_steps = max(args.max_steps - args.warmup_steps, 1)
        progress = min(max(step - args.warmup_steps, 0) / decay_steps, 1.0)
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * (1.0 - progress)

    return torch_module.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _init_deepspeed_zero2(draft: Any, optimizer: Any, scheduler: Any, args: TrainDFlashArgs) -> tuple[Any, Any, Any]:
    try:
        import deepspeed
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("DeepSpeed ZeRO-2 requires the `deepspeed` package.") from exc

    ds_config = {
        "train_micro_batch_size_per_gpu": 1,
        # Each sample runs max_anchors backward calls, so the true number of
        # micro-steps per optimizer step is batch_size * max_anchors.
        "gradient_accumulation_steps": max(1, args.batch_size * args.max_anchors),
        "gradient_clipping": 1.0,
        "zero_optimization": {"stage": 2},
        "bf16": {"enabled": args.dtype == "bfloat16"},
        "fp16": {"enabled": args.dtype == "float16"},
    }
    engine, optimizer, _, scheduler = deepspeed.initialize(
        model=draft,
        model_parameters=draft.parameters(),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config,
    )
    return engine, optimizer, scheduler


def _build_draft_config(target_config: Any, args: TrainDFlashArgs, target_layer_ids: list[int]) -> Any:
    cfg = copy.deepcopy(target_config)
    cfg.num_hidden_layers = args.num_draft_layers
    cfg.num_target_layers = target_config.num_hidden_layers
    cfg.layer_types = ["full_attention"] * args.num_draft_layers
    cfg.dflash_config = {
        "variant": args.dflash_variant,
        "target_layer_ids": target_layer_ids,
        "block_size": args.block_size,
        "mask_token_id": args.mask_token_id,
    }
    cfg.architectures = [
        "DFlashBaseDraftModel"
        if args.dflash_variant == "dflash_base"
        else "Qwen3DFlashDraftModel"
    ]
    return cfg


def _resolve_draft_model_class(variant: str) -> Any:
    if variant == "dflash_base":
        from rexspec.reference.dflash_base.qwen3 import DFlashBaseDraftModel

        return DFlashBaseDraftModel
    from rexspec.models.dflash.qwen3 import Qwen3DFlashDraftModel

    return Qwen3DFlashDraftModel


def _resolve_block_loss(variant: str) -> Any:
    if variant == "dflash_base":
        from rexspec.reference.dflash_base.qwen3 import dflash_base_block_kl

        return dflash_base_block_kl
    return _dflash_block_kl


def _validate_resume_variant(resume_from: str, variant: str, auto_config: Any) -> None:
    config = auto_config.from_pretrained(resume_from, trust_remote_code=True)
    dflash_config = getattr(config, "dflash_config", {}) or {}
    saved_variant = dflash_config.get("variant")
    looks_like_base = (
        int(getattr(config, "num_hidden_layers", -1)) == 5
        and int(dflash_config.get("mask_token_id", -1)) == 151669
    )
    if variant == "dflash_base":
        from rexspec.reference.dflash_base.config import DFLASH_BASE_CONTRACT

        DFLASH_BASE_CONTRACT.validate_model_config(config)
        return
    if saved_variant == "dflash_base" or looks_like_base:
        raise ValueError(
            "Cannot resume a dflash_base checkpoint with dflash_variant='dflash'."
        )


class _HiddenStateFetchError(RuntimeError):
    """Transient failure fetching hidden states (e.g. vLLM timeout).

    Raised so the training loop can skip the sample and re-draw instead of
    crashing the whole (possibly multi-hour, multi-GPU) run.
    """


class _HiddenStateSource:
    def __init__(self, index: list[dict[str, Any]]) -> None:
        self.index = index

    def load(self, entry: dict[str, Any], *, device: Any, dtype: Any, torch_module: Any) -> dict[str, Any]:
        raise NotImplementedError


class _OfflineHiddenStateSource(_HiddenStateSource):
    def __init__(self, cache_dir: Path, index: list[dict[str, Any]]) -> None:
        super().__init__(index)
        self.cache_dir = cache_dir

    def load(self, entry: dict[str, Any], *, device: Any, dtype: Any, torch_module: Any) -> dict[str, Any]:
        shard = torch_module.load(
            self.cache_dir / entry["hidden_path"], map_location=device, weights_only=True
        )
        if "verifier_last_hidden" not in shard:
            raise ValueError(
                f"{entry['hidden_path']} does not contain verifier_last_hidden. "
                "Re-run scripts/extract_hidden_states.py with the current code."
            )
        return shard


class _VLLMOnlineHiddenStateSource(_HiddenStateSource):
    def __init__(
        self,
        *,
        index: list[dict[str, Any]],
        endpoint: str,
        model: str | None,
        hidden_states_dir: Path,
        include_verifier_last_layer: bool,
        on_generate: str,
        request_timeout: float,
        max_retries: int,
        target_layer_ids: list[int],
    ) -> None:
        super().__init__(index)
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.hidden_states_dir = hidden_states_dir
        self.hidden_states_dir.mkdir(parents=True, exist_ok=True)
        self.include_verifier_last_layer = include_verifier_last_layer
        self.on_generate = on_generate
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.target_layer_ids = target_layer_ids
        self._client = None

    def load(self, entry: dict[str, Any], *, device: Any, dtype: Any, torch_module: Any) -> dict[str, Any]:
        sample_idx = int(entry["sample_index"])
        cached_path = self.hidden_states_dir / f"hs_{sample_idx}.safetensors"
        hs_path = cached_path if cached_path.exists() else Path(self._generate(entry["input_ids"]))
        loaded = self._load_safetensors(hs_path, device=device)
        token_ids = loaded.get("token_ids")
        if token_ids is None:
            raise ValueError(f"{hs_path} does not contain token_ids.")
        expected = torch_module.tensor(entry["input_ids"], dtype=token_ids.dtype, device=token_ids.device)
        if not torch_module.equal(token_ids, expected):
            raise ValueError(f"vLLM hidden states token_ids do not match sample {sample_idx}.")

        hidden_states = loaded["hidden_states"].to(device=device, dtype=dtype)
        expected_layers = len(self.target_layer_ids) + int(self.include_verifier_last_layer)
        if hidden_states.ndim != 3 or hidden_states.shape[1] != expected_layers:
            raise ValueError(
                f"Expected vLLM hidden_states shape [seq_len, {expected_layers}, hidden_size] "
                f"for target_layer_ids={self.target_layer_ids} plus verifier last layer, "
                f"got {tuple(hidden_states.shape)}. Start vLLM with scripts/launch_vllm.py "
                "and matching --target-layer-ids / --include-last-layer settings."
            )
        if hidden_states.shape[0] != token_ids.shape[0]:
            raise ValueError(
                f"vLLM returned {hidden_states.shape[0]} hidden-state tokens for "
                f"{token_ids.shape[0]} input tokens in sample {sample_idx}. "
                "Prefix caching must be disabled for full-sequence hidden extraction."
            )

        if self.on_generate == "cache" and hs_path != cached_path:
            shutil.move(str(hs_path), cached_path)
        elif self.on_generate == "delete" and hs_path != cached_path:
            hs_path.unlink(missing_ok=True)

        return {
            "target_hidden": hidden_states[:, :-1].flatten(1),
            "verifier_last_hidden": hidden_states[:, -1],
        }

    def _load_safetensors(self, path: Path, *, device: Any) -> dict[str, Any]:
        self._wait_for_lock(path)
        try:
            from safetensors.torch import load_file
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("Online vLLM training requires `safetensors`.") from exc
        if not path.exists():
            raise FileNotFoundError(f"vLLM hidden states file not found: {path}")
        return load_file(path, device=str(device))

    def _generate(self, input_ids: list[int]) -> str:
        client = self._openai_client()
        model = self._model_id(client)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.completions.create(
                    model=model,
                    prompt=input_ids,
                    max_tokens=1,
                    extra_body={"return_token_ids": True},
                    timeout=self.request_timeout,
                )
                return self._hidden_states_path_from_response(response, input_ids)
            except Exception as exc:  # pragma: no cover - exercised against live vLLM.
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(2 ** attempt)
        raise _HiddenStateFetchError(
            f"Failed to fetch vLLM hidden states after retries: {last_error}"
        ) from last_error

    def _openai_client(self) -> Any:
        if self._client is None:
            try:
                import openai
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError("Online vLLM training requires `openai`.") from exc
            self._client = openai.OpenAI(base_url=self.endpoint, api_key="EMPTY", max_retries=0)
        return self._client

    def _model_id(self, client: Any) -> str:
        if self.model is not None:
            return self.model
        models = client.models.list()
        self.model = models.data[0].id
        return self.model

    @staticmethod
    def _hidden_states_path_from_response(response: Any, input_ids: list[int]) -> str:
        prompt_token_ids = getattr(response.choices[0], "prompt_token_ids", None)
        if prompt_token_ids is None:
            prompt_token_ids = getattr(response, "prompt_token_ids", None)
        if prompt_token_ids is not None and list(prompt_token_ids) != list(input_ids):
            raise ValueError("vLLM response prompt_token_ids do not match request input_ids.")
        kv_transfer_params = getattr(response, "kv_transfer_params", None)
        if kv_transfer_params is None:
            raise ValueError("vLLM response missing kv_transfer_params.hidden_states_path.")
        hidden_states_path = kv_transfer_params.get("hidden_states_path")
        if not hidden_states_path:
            raise ValueError("vLLM response hidden_states_path is empty.")
        return str(hidden_states_path)

    @staticmethod
    def _wait_for_lock(path: Path, timeout: float = 10.0) -> None:
        lock_path = Path(str(path) + ".lock")
        if not lock_path.exists():
            return
        try:
            fd = os.open(lock_path, os.O_RDONLY)
        except FileNotFoundError:
            return
        try:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for hidden states lock: {lock_path}") from None
                    time.sleep(0.1)
        finally:
            os.close(fd)
        lock_path.unlink(missing_ok=True)


@dataclass(slots=True)
class _PreparedSample:
    entry: dict[str, Any]
    shard: dict[str, Any]
    fetch_error: _HiddenStateFetchError | None = None


class _TrainingSampleLoader:
    """Load samples in order, optionally overlapping online fetch with training."""

    def __init__(
        self,
        sample_iter: Any,
        source: _HiddenStateSource,
        *,
        device: Any,
        dtype: Any,
        torch_module: Any,
        prefetch_depth: int,
    ) -> None:
        self._sample_iter = sample_iter
        self._source = source
        self._device = device
        self._dtype = dtype
        self._torch_module = torch_module
        self._executor: ThreadPoolExecutor | None = None
        self._pending: deque[Future[_PreparedSample]] = deque()
        if prefetch_depth > 0:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="dflash-hidden-prefetch",
            )
            for _ in range(prefetch_depth):
                self._submit_one()

    def __iter__(self) -> "_TrainingSampleLoader":
        return self

    def __next__(self) -> _PreparedSample:
        if self._executor is None:
            entry = next(self._sample_iter)
            return self._prepare(entry, self._device)
        if not self._pending:
            raise StopIteration
        future = self._pending.popleft()
        self._submit_one()
        return future.result()

    def close(self) -> None:
        if self._executor is None:
            return
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
        self._executor = None

    def _submit_one(self) -> None:
        if self._executor is None:
            return
        try:
            entry = next(self._sample_iter)
        except StopIteration:
            return
        self._pending.append(self._executor.submit(self._prepare, entry, "cpu"))

    def _prepare(self, entry: dict[str, Any], device: Any) -> _PreparedSample:
        try:
            shard = self._source.load(
                entry,
                device=device,
                dtype=self._dtype,
                torch_module=self._torch_module,
            )
        except _HiddenStateFetchError as exc:
            return _PreparedSample(entry=entry, shard={}, fetch_error=exc)
        return _PreparedSample(entry=entry, shard=shard)


def _build_hidden_state_source(
    args: TrainDFlashArgs,
    cache_dir: Path,
    target_layer_ids: list[int],
) -> _HiddenStateSource:
    if args.training_mode == "offline":
        return _OfflineHiddenStateSource(cache_dir, _read_jsonl(cache_dir / "index.jsonl"))
    if args.tokenized is None:
        raise ValueError("--tokenized is required when training_mode='online-vllm'.")
    if args.hidden_states_dir is None:
        args.hidden_states_dir = str(Path(args.output_dir) / "online_hidden_states")
    hidden_states_dir = Path(args.hidden_states_dir)
    return _VLLMOnlineHiddenStateSource(
        index=_read_tokenized_arrow_rows(Path(args.tokenized)),
        endpoint=args.vllm_endpoint,
        model=args.vllm_model,
        hidden_states_dir=hidden_states_dir,
        include_verifier_last_layer=args.include_verifier_last_layer,
        on_generate=args.on_generate,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        target_layer_ids=target_layer_ids,
    )


def _print_train_summary(
    *,
    args: TrainDFlashArgs,
    cache_dir: Path,
    output_dir: Path,
    training_mode: str,
    num_samples: int,
    steps_per_epoch: int,
    target_layer_ids: list[int],
    num_target_layers: int,
    dtype_name: str,
) -> None:
    rows = [
        ("target_model", args.target_model),
        ("training_mode", training_mode),
        ("cache_dir", str(cache_dir) if training_mode == "offline" else "n/a"),
        ("tokenized", str(args.tokenized) if args.tokenized else "n/a"),
        ("vllm_endpoint", args.vllm_endpoint if training_mode == "online-vllm" else "n/a"),
        ("prefetch_depth", str(args.prefetch_depth) if training_mode == "online-vllm" else "n/a"),
        ("hidden_states_dir", str(args.hidden_states_dir) if args.hidden_states_dir else "n/a"),
        ("include_verifier_last_layer", str(args.include_verifier_last_layer)),
        ("output_dir", str(output_dir)),
        ("samples", str(num_samples)),
        ("batch_size", str(args.batch_size)),
        ("epochs", _format_optional_float(args.epochs)),
        ("steps_per_epoch", str(steps_per_epoch)),
        ("max_steps", str(args.max_steps)),
        ("num_draft_layers", str(args.num_draft_layers)),
        ("target_layers", f"{target_layer_ids} / {num_target_layers}"),
        ("block_size", str(args.block_size)),
        ("rollout_steps", str(args.rollout_steps)),
        ("max_anchors", str(args.max_anchors)),
        ("learning_rate", f"{args.learning_rate:.2e}"),
        ("warmup_steps", str(args.warmup_steps)),
        ("dtype", dtype_name),
        ("device", args.device),
    ]
    table = Table(title="RexSpec DFlash Training", show_header=True, header_style="bold")
    table.add_column("Parameter", no_wrap=True)
    table.add_column("Value")
    for name, value in rows:
        table.add_row(name, value)
    Console().print(table)


def _print_train_done(*, final_dir: Path, global_step: int, elapsed_sec: float) -> None:
    message = (
        f"[train] done steps={global_step} elapsed={_format_duration(elapsed_sec)} "
        f"final={final_dir}"
    )
    Console().print(f"[bold green]{message}[/bold green]")


def _format_optional_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4g}"


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{sec:.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes)}m{sec:.0f}s"


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _reconcile_train_log_for_resume(path: Path, global_step: int) -> None:
    """Drop post-checkpoint rows and collapse duplicate steps before resuming."""

    if not path.exists():
        return
    rows_by_step: dict[int, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        step = row.get("step")
        if isinstance(step, int) and step <= global_step:
            rows_by_step[step] = row
    with path.open("w", encoding="utf-8") as handle:
        for step in sorted(rows_by_step):
            handle.write(json.dumps(rows_by_step[step], ensure_ascii=False) + "\n")


def _current_lr(optimizer: Any) -> float:
    try:
        return float(optimizer.param_groups[0]["lr"])
    except (AttributeError, IndexError, KeyError):
        return 0.0


def _cuda_memory_metrics(torch_module: Any) -> dict[str, float]:
    if not torch_module.cuda.is_available():
        return {}
    return {
        "cuda_memory_allocated_gb": torch_module.cuda.memory_allocated() / 1e9,
        "cuda_max_memory_allocated_gb": torch_module.cuda.max_memory_allocated() / 1e9,
    }


def _init_wandb(args: TrainDFlashArgs) -> Any | None:
    if args.wandb_project is None:
        return None
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("wandb logging requires the `wandb` package.") from exc
    run_id = _resolve_wandb_run_id(args, wandb)
    return wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        id=run_id,
        resume=args.wandb_resume,
        config=asdict(args),
        dir=args.output_dir,
    )


def _resolve_wandb_run_id(args: TrainDFlashArgs, wandb_module: Any) -> str:
    run_id_path = Path(args.output_dir) / "wandb_run_id.txt"
    if args.wandb_run_id:
        run_id = args.wandb_run_id
    elif run_id_path.exists():
        run_id = run_id_path.read_text(encoding="utf-8").strip()
        if not run_id:
            raise ValueError(f"WandB run ID file is empty: {run_id_path}")
    else:
        run_id = str(wandb_module.util.generate_id())
    run_id_path.parent.mkdir(parents=True, exist_ok=True)
    run_id_path.write_text(run_id + "\n", encoding="utf-8")
    args.wandb_run_id = run_id
    return run_id


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_tokenized_arrow_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.ipc as ipc
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Online vLLM training requires `pyarrow`.") from exc

    rows: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            for idx, row in enumerate(reader.read_all().to_pylist()):
                rows.append(
                    {
                        "sample_index": idx,
                        "sample_id": row["sample_id"],
                        "input_ids": row["input_ids"],
                        "prompt_len": int(row["prompt_len"]),
                    }
                )
    return rows


def _require_torch() -> Any:
    if torch is None:
        raise ModuleNotFoundError("DFlash training utilities require `torch`.")
    return torch


def _torch_dtype(name: str) -> Any:
    torch_module = _require_torch()
    if name == "auto":
        return torch_module.bfloat16
    try:
        return getattr(torch_module, name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype {name!r}.") from exc


def _save_checkpoint(model: Any, config: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    config.save_pretrained(output_dir)


def _save_trainer_state(
    output_dir: Path,
    optimizer: Any,
    scheduler: Any,
    global_step: int,
    torch_module: Any,
    *,
    consumed_samples_by_rank: list[int],
    seen_samples_by_rank: list[int],
    wandb_run_id: str | None,
) -> None:
    """Persist optimizer/scheduler/step so a later run can resume exactly."""

    torch_module.save(
        {
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "consumed_samples_per_rank": consumed_samples_by_rank,
            "seen_samples_per_rank": seen_samples_by_rank,
            "wandb_run_id": wandb_run_id,
        },
        output_dir / "trainer_state.pt",
    )


def _infer_step_from_name(resume_from: str) -> int:
    match = re.search(r"checkpoint-(\d+)", Path(resume_from).name)
    return int(match.group(1)) if match else 0


def _restore_trainer_state(
    resume_from: str,
    optimizer: Any,
    scheduler: Any,
    *,
    batch_size: int,
    world_size: int,
    torch_module: Any,
    is_main: bool,
) -> _TrainerProgress:
    """Restore optimizer/scheduler/step from a checkpoint.

    Exact resume when ``trainer_state.pt`` is present. Otherwise fall back to a
    warm start: keep the loaded draft weights, restart the optimizer moments, and
    fast-forward the LR schedule to the step inferred from the checkpoint name so
    the learning rate continues from the right place.
    """

    state_path = Path(resume_from) / "trainer_state.pt"
    if state_path.exists():
        state = torch_module.load(state_path, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = int(state["global_step"])
        default_seen = global_step * max(batch_size, 1)
        consumed = state.get("consumed_samples_per_rank")
        seen = state.get("seen_samples_per_rank")
        if consumed is None:
            consumed = [default_seen] * world_size
        if seen is None:
            seen = [default_seen] * world_size
        if len(consumed) != world_size or len(seen) != world_size:
            raise ValueError(
                "Exact resume requires the same world size as the checkpoint: "
                f"checkpoint={len(consumed)}, current={world_size}."
            )
        if is_main:
            print(f"[resume] restored optimizer/scheduler, continuing from step {global_step}")
        return _TrainerProgress(
            global_step=global_step,
            consumed_samples_by_rank=[int(value) for value in consumed],
            seen_samples_by_rank=[int(value) for value in seen],
            wandb_run_id=state.get("wandb_run_id"),
        )

    global_step = _infer_step_from_name(resume_from)
    for _ in range(global_step):
        scheduler.step()
    if is_main:
        print(
            f"[resume] no trainer_state.pt; warm start from step {global_step} "
            "(optimizer moments reset, LR schedule fast-forwarded)"
        )
    fallback_samples = global_step * max(batch_size, 1)
    return _TrainerProgress(
        global_step=global_step,
        consumed_samples_by_rank=[fallback_samples] * world_size,
        seen_samples_by_rank=[fallback_samples] * world_size,
    )


__all__ = [
    "DEFAULT_TARGET_MODEL",
    "TrainDFlashArgs",
    "train_dflash",
]
