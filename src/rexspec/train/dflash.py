"""Minimal offline DFlash trainer."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - allows CLI help without torch.
    torch = None

from rexspec.models.dflash.base import build_target_layer_ids


DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"


@dataclass(slots=True)
class TrainDFlashArgs:
    cache_dir: str
    target_model: str = DEFAULT_TARGET_MODEL
    output_dir: str = "outputs/train/dflash_qwen3_8b_open_perfectblend"
    num_draft_layers: int = 6
    block_size: int = 16
    mask_token_id: int = 151643
    batch_size: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 1000
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1
    save_every: int = 500
    rollout_steps: int = 4
    dflash_decay_gamma: float = 4.0
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 42
    trust_remote_code: bool = True
    deepspeed_zero2: bool = False
    log_every: int = 10
    wandb_project: str | None = None
    wandb_run_name: str | None = None


def train_dflash(args: TrainDFlashArgs) -> Path:
    """Train a Qwen3 DFlash draft model from an offline target-hidden cache."""

    torch_module = _require_torch()
    try:
        from tqdm import tqdm
        from transformers import AutoConfig, AutoModelForCausalLM
        from rexspec.models.dflash.qwen3 import Qwen3DFlashDraftModel
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("DFlash training requires `transformers` and `tqdm`.") from exc

    if args.rollout_steps < 1:
        raise ValueError("rollout_steps must be >= 1.")
    if args.rollout_steps >= args.block_size:
        raise ValueError("rollout_steps must be smaller than block_size.")

    random.seed(args.seed)
    torch_module.manual_seed(args.seed)
    device = torch_module.device(args.device)
    dtype = _torch_dtype(args.dtype)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(
        json.dumps(asdict(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log_path = output_dir / "train_log.jsonl"
    wandb_run = _init_wandb(args)

    target_config = AutoConfig.from_pretrained(args.target_model, trust_remote_code=args.trust_remote_code)
    num_target_layers = target_config.num_hidden_layers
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

    draft_config = _build_draft_config(target_config, args, target_layer_ids)
    draft = Qwen3DFlashDraftModel(draft_config).to(device=device, dtype=dtype)

    cache_dir = Path(args.cache_dir)
    index = _read_jsonl(cache_dir / "index.jsonl")
    if not index:
        raise ValueError(f"No samples found in {cache_dir / 'index.jsonl'}.")

    optimizer = torch_module.optim.AdamW(draft.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = _build_warmup_decay_scheduler(optimizer, args, torch_module)
    ds_engine = None
    if args.deepspeed_zero2:
        ds_engine, optimizer, scheduler = _init_deepspeed_zero2(draft, optimizer, scheduler, args)
        draft = ds_engine
    max_anchors = 1

    print(
        f"[train] cache={cache_dir} samples={len(index)} block_size={args.block_size} "
        f"rollout_steps={args.rollout_steps} num_draft_layers={args.num_draft_layers} "
        f"target_layer_ids={target_layer_ids}"
    )

    draft.train()
    global_step = 0
    pending = 0
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(index)))
    train_start = time.perf_counter()
    pending_losses: list[float] = []
    pending_anchors = 0
    seen_samples = 0

    with tqdm(total=args.max_steps, desc="train") as progress:
        while global_step < args.max_steps:
            random.shuffle(order)
            for sample_idx in order:
                if global_step >= args.max_steps:
                    break
                loss_val = _train_sample(
                    index[sample_idx],
                    cache_dir,
                    draft,
                    embed,
                    lm_head,
                    args,
                    device,
                    dtype,
                    torch_module,
                    max_anchors,
                )
                if loss_val is None:
                    continue
                pending += 1
                seen_samples += 1
                pending_losses.append(loss_val["loss"])
                pending_anchors += int(loss_val["anchors"])
                if pending >= args.batch_size:
                    if ds_engine is not None:
                        ds_engine.step()
                    else:
                        torch_module.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    global_step += 1
                    progress.update(1)
                    mean_loss = sum(pending_losses) / max(len(pending_losses), 1)
                    lr = _current_lr(optimizer)
                    elapsed = time.perf_counter() - train_start
                    metrics = {
                        "step": global_step,
                        "loss": mean_loss,
                        "learning_rate": lr,
                        "samples": seen_samples,
                        "anchors": pending_anchors,
                        "elapsed_sec": elapsed,
                        "samples_per_sec": seen_samples / max(elapsed, 1e-8),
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
                        progress.set_postfix(loss=f"{mean_loss:.4f}", lr=f"{lr:.2e}")
                    pending_losses.clear()
                    pending_anchors = 0
                    if args.save_every > 0 and global_step % args.save_every == 0:
                        checkpoint_model = ds_engine.module if ds_engine is not None else draft
                        _save_checkpoint(checkpoint_model, draft_config, output_dir / f"checkpoint-{global_step:06d}")

    final_dir = output_dir / "final"
    _save_checkpoint(ds_engine.module if ds_engine is not None else draft, draft_config, final_dir)
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[train] done global_step={global_step} -> {final_dir}")
    return final_dir


def _train_sample(
    entry: dict[str, Any],
    cache_dir: Path,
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
    shard = torch_module.load(
        cache_dir / entry["hidden_path"], map_location=device, weights_only=True
    )
    if "verifier_last_hidden" not in shard:
        raise ValueError(
            f"{entry['hidden_path']} does not contain verifier_last_hidden. "
            "Re-run scripts/extract_hidden_states.py with the current code."
        )
    hidden = shard["target_hidden"].to(dtype)
    verifier_last_hidden = shard["verifier_last_hidden"].to(dtype)

    anchors = _sample_anchor_positions(prompt_len, seq_len, args.block_size, args.rollout_steps, max_anchors)
    if not anchors:
        return None

    last_loss = 0.0
    for anchor in anchors:
        loss = _dflash_block_kl(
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
        if hasattr(draft, "backward"):
            draft.backward(loss / args.batch_size)
        else:
            (loss / args.batch_size).backward()
        last_loss = float(loss.detach().item())
    return {"loss": last_loss, "anchors": float(len(anchors))}


def _sample_anchor_positions(
    prompt_len: int,
    seq_len: int,
    block_size: int,
    rollout_steps: int,
    max_anchors: int,
) -> list[int]:
    """Pick anchors whose rollout targets are inside the assistant span."""

    candidates = []
    max_anchor = min(seq_len - rollout_steps - 1, seq_len - block_size)
    for anchor in range(max(0, prompt_len - 1), max_anchor + 1):
        if anchor + 1 >= prompt_len:
            candidates.append(anchor)
    if len(candidates) <= max_anchors:
        return candidates
    return random.sample(candidates, max_anchors)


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
        "gradient_accumulation_steps": max(1, args.batch_size),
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
        "target_layer_ids": target_layer_ids,
        "block_size": args.block_size,
        "mask_token_id": args.mask_token_id,
    }
    return cfg


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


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
    return wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=asdict(args),
        dir=args.output_dir,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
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


__all__ = [
    "DEFAULT_TARGET_MODEL",
    "TrainDFlashArgs",
    "train_dflash",
]
