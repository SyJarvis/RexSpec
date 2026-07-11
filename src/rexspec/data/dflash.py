"""DFlash offline data preparation and target-signal extraction."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - allows prepare/help without torch.
    torch = None

try:
    from tqdm import tqdm
except ModuleNotFoundError:  # pragma: no cover - keeps scripts usable in minimal envs.
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:
        return iterable

from rexspec.models.dflash.base import build_target_layer_ids


DEFAULT_DATASET = "mlabonne/open-perfectblend"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"


@dataclass(slots=True)
class PrepareDataArgs:
    dataset: str = DEFAULT_DATASET
    split: str = "train"
    tokenizer: str = DEFAULT_TARGET_MODEL
    output_dir: str = "cache/train/dflash/qwen3_8b_open_perfectblend"
    max_samples: int | None = None
    max_length: int = 4096
    seed: int = 42
    trust_remote_code: bool = True
    enable_thinking: bool = False


@dataclass(slots=True)
class ExtractHiddenStatesArgs:
    tokenized: str
    target_model: str = DEFAULT_TARGET_MODEL
    output_dir: str = "cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden"
    backend: str = "transformers"
    num_draft_layers: int = 6
    target_layer_ids: list[int] | None = None
    dtype: str = "bfloat16"
    device: str = "cuda"
    trust_remote_code: bool = True
    max_samples: int | None = None


def prepare_dflash_data(args: PrepareDataArgs) -> Path:
    """Load ShareGPT-style data and write tokenized samples to Arrow IPC."""

    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "DFlash data preparation requires `datasets`, `transformers`, and `pyarrow`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    dataset = load_dataset(args.dataset, split=args.split)
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    if args.max_samples is not None:
        indices = indices[: args.max_samples]

    print(
        f"[prepare] dataset={args.dataset} split={args.split} "
        f"total_rows={len(dataset)} sampled={len(indices)}"
    )

    rows: list[dict[str, Any]] = []
    skipped = 0
    for idx in tqdm(indices, desc="Tokenizing"):
        row = dataset[int(idx)]
        conversations = _normalize_conversations(row.get("conversations"))
        prompt_messages, full_messages = _split_last_assistant_turn(conversations)
        if not prompt_messages or len(full_messages) <= len(prompt_messages):
            skipped += 1
            continue

        prompt_ids = _apply_chat_template(
            tokenizer,
            prompt_messages,
            enable_thinking=args.enable_thinking,
            add_generation_prompt=True,
        )
        input_ids = _apply_chat_template(
            tokenizer,
            full_messages,
            enable_thinking=args.enable_thinking,
            add_generation_prompt=False,
        )
        if len(input_ids) <= len(prompt_ids) + 1:
            skipped += 1
            continue

        input_ids = input_ids[: args.max_length]
        prompt_len = min(len(prompt_ids), len(input_ids) - 2)
        rows.append(
            {
                "sample_id": str(row.get("id") or f"{args.dataset}-{idx}"),
                "source": str(row.get("source") or args.dataset),
                "input_ids": input_ids,
                "prompt_len": prompt_len,
                "metadata": json.dumps({"dataset": args.dataset, "split": args.split, "row_index": int(idx)}),
            }
        )

    num_tokens = sum(len(r["input_ids"]) for r in rows)
    avg_len = num_tokens / len(rows) if rows else 0
    print(
        f"[prepare] kept={len(rows)} skipped={skipped} "
        f"total_tokens={num_tokens} avg_seq_len={avg_len:.1f}"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrow_path = output_dir / "tokenized.arrow"
    table = pa.Table.from_pylist(rows)
    with arrow_path.open("wb") as handle:
        with ipc.new_file(handle, table.schema) as writer:
            writer.write_table(table)

    manifest = {
        "created_at": int(time.time()),
        "kind": "rexspec.dflash.tokenized",
        "args": asdict(args),
        "num_samples": len(rows),
    }
    (output_dir / "tokenized.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return arrow_path


def extract_dflash_hidden_states(args: ExtractHiddenStatesArgs) -> Path:
    """Cache selected target hidden states for tokenized samples."""

    if args.backend != "transformers":
        raise NotImplementedError(
            "SGLang/OpenAI-compatible HTTP APIs do not expose per-layer hidden_states by default. "
            "Use --backend transformers for the first offline cache, or add a custom SGLang endpoint."
        )

    torch_module = _require_torch()
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        from rexspec.models.dflash.base import extract_context_feature
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Hidden-state extraction requires `transformers`.") from exc

    samples = _read_arrow_rows(Path(args.tokenized))
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    print(f"[extract] tokenized={args.tokenized} samples={len(samples)}")

    dtype = _torch_dtype(args.dtype)
    device = torch_module.device(args.device)
    target_config = AutoConfig.from_pretrained(args.target_model, trust_remote_code=args.trust_remote_code)
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    target.eval()

    target_layer_ids = args.target_layer_ids or build_target_layer_ids(
        target_config.num_hidden_layers,
        args.num_draft_layers,
    )
    output_dir = Path(args.output_dir)
    shard_dir = output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, Any]] = []
    with torch_module.inference_mode():
        for row_idx, row in enumerate(tqdm(samples, desc="Extracting")):
            input_ids = torch_module.tensor([row["input_ids"]], dtype=torch_module.long, device=device)
            output = target(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            target_hidden = extract_context_feature(output.hidden_states, target_layer_ids)[0].cpu()
            verifier_last_hidden = output.hidden_states[-1][0].cpu()
            shard_name = f"sample-{row_idx:06d}.pt"
            torch_module.save(
                {
                    "target_hidden": target_hidden,
                    "verifier_last_hidden": verifier_last_hidden,
                },
                shard_dir / shard_name,
            )
            index_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "input_ids": row["input_ids"],
                    "prompt_len": int(row["prompt_len"]),
                    "hidden_path": f"shards/{shard_name}",
                }
            )

    _write_jsonl(output_dir / "index.jsonl", index_rows)
    manifest = {
        "created_at": int(time.time()),
        "kind": "rexspec.dflash.target_hidden",
        "args": asdict(args),
        "num_samples": len(index_rows),
        "signal_fields": ["target_hidden", "verifier_last_hidden"],
        "target_layer_ids": target_layer_ids,
        "hidden_size": target_config.hidden_size,
        "num_target_layers": target_config.num_hidden_layers,
        "vocab_size": target_config.vocab_size,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def _normalize_conversations(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    conversations = []
    for turn in value:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role") or turn.get("from")
        content = turn.get("content") or turn.get("value")
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        if role in {"system", "user", "assistant"} and content:
            conversations.append({"role": str(role), "content": str(content)})
    return conversations


def _split_last_assistant_turn(conversations: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    for idx in range(len(conversations) - 1, -1, -1):
        if conversations[idx]["role"] == "assistant":
            return conversations[:idx], conversations[: idx + 1]
    return [], []


def _apply_chat_template(tokenizer: Any, messages: list[dict[str, str]], *, enable_thinking: bool, add_generation_prompt: bool) -> list[int]:
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        result = tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        result = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(result, list):
        result = result["input_ids"]
    return result


def _read_arrow_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.ipc as ipc
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Reading tokenized DFlash data requires `pyarrow`.") from exc

    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            return reader.read_all().to_pylist()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _require_torch() -> Any:
    if torch is None:
        raise ModuleNotFoundError("DFlash hidden-state extraction requires `torch`.")
    return torch


def _torch_dtype(name: str) -> Any:
    torch_module = _require_torch()
    if name == "auto":
        return torch_module.bfloat16
    try:
        return getattr(torch_module, name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype {name!r}.") from exc


__all__ = [
    "DEFAULT_DATASET",
    "DEFAULT_TARGET_MODEL",
    "ExtractHiddenStatesArgs",
    "PrepareDataArgs",
    "extract_dflash_hidden_states",
    "prepare_dflash_data",
]
