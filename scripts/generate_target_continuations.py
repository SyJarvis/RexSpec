#!/usr/bin/env python3
"""Replace dataset continuations with greedy target-model generations."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

import openai
import pyarrow as pa
import pyarrow.ipc as ipc
from tqdm import tqdm


_CLIENTS = threading.local()


def _count_rows(path: Path) -> tuple[int, pa.Schema]:
    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            return (
                sum(
                    reader.get_batch(batch_index).num_rows
                    for batch_index in range(reader.num_record_batches)
                ),
                reader.schema,
            )


def _iter_row_shards(
    path: Path,
    *,
    limit: int,
    shard_size: int,
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    shard_index = 0
    rows: list[dict[str, Any]] = []
    rows_read = 0
    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            for batch_index in range(reader.num_record_batches):
                if rows_read >= limit:
                    break
                batch = reader.get_batch(batch_index)
                batch_offset = 0
                while batch_offset < batch.num_rows and rows_read < limit:
                    take = min(
                        shard_size - len(rows),
                        batch.num_rows - batch_offset,
                        limit - rows_read,
                    )
                    rows.extend(batch.slice(batch_offset, take).to_pylist())
                    rows_read += take
                    batch_offset += take
                    if len(rows) == shard_size:
                        yield shard_index, rows
                        shard_index += 1
                        rows = []
    if rows:
        yield shard_index, rows


def _cleanup_hidden_file(path_value: str | None) -> None:
    if not path_value:
        return
    path = Path(path_value)
    lock_path = Path(f"{path}.lock")
    if lock_path.exists():
        with lock_path.open("rb") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        lock_path.unlink(missing_ok=True)
    path.unlink(missing_ok=True)


def _generate_one(
    row: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    max_new_tokens: int,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    prompt_len = int(row["prompt_len"])
    prompt_ids = list(row["input_ids"][:prompt_len])
    client = getattr(_CLIENTS, "client", None)
    if client is None:
        client = openai.OpenAI(
            base_url=endpoint,
            api_key="EMPTY",
            max_retries=0,
            timeout=timeout,
        )
        _CLIENTS.client = client
    for attempt in range(max_retries + 1):
        try:
            response = client.completions.create(
                model=model,
                prompt=prompt_ids,
                max_tokens=max_new_tokens,
                temperature=0,
                top_p=1,
                extra_body={"return_token_ids": True},
            )
            break
        except Exception:
            if attempt >= max_retries:
                raise
            time.sleep(min(2**attempt, 30))
    completion_ids = list(response.choices[0].token_ids or [])
    kv_params = getattr(response, "kv_transfer_params", None) or {}
    _cleanup_hidden_file(kv_params.get("hidden_states_path"))
    return {
        **row,
        "input_ids": prompt_ids + completion_ids,
        "prompt_len": prompt_len,
    }


def _shard_path(shards_dir: Path, shard_index: int) -> Path:
    return shards_dir / f"part-{shard_index:06d}.arrow"


def _arrow_row_count(path: Path) -> int:
    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            return sum(
                reader.get_batch(batch_index).num_rows
                for batch_index in range(reader.num_record_batches)
            )


def _write_rows_atomic(
    path: Path,
    rows: list[dict[str, Any]],
    schema: pa.Schema,
) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    table = pa.Table.from_pylist(rows, schema=schema)
    with temporary.open("wb") as handle:
        with ipc.new_file(handle, schema) as writer:
            writer.write_table(table)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _prepare_shards_dir(
    *,
    shards_dir: Path,
    manifest: dict[str, Any],
    resume: bool,
) -> None:
    manifest_path = shards_dir / "manifest.json"
    if shards_dir.exists():
        if not resume:
            raise FileExistsError(
                f"Shard directory already exists: {shards_dir}. "
                "Pass --resume to continue or remove it to start over."
            )
        if not manifest_path.exists():
            raise ValueError(f"Missing resume manifest: {manifest_path}")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                "Resume arguments do not match the existing shard manifest.\n"
                f"existing={existing}\nrequested={manifest}"
            )
        return
    shards_dir.mkdir(parents=True)
    _write_json_atomic(manifest_path, manifest)


def _merge_shards(
    *,
    shards_dir: Path,
    output: Path,
    schema: pa.Schema,
    num_shards: int,
) -> None:
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    with temporary.open("wb") as output_handle:
        with ipc.new_file(output_handle, schema) as writer:
            for shard_index in range(num_shards):
                path = _shard_path(shards_dir, shard_index)
                with path.open("rb") as shard_handle:
                    with ipc.open_file(shard_handle) as reader:
                        if reader.schema != schema:
                            raise ValueError(f"Schema mismatch in {path}")
                        for batch_index in range(reader.num_record_batches):
                            writer.write_batch(reader.get_batch(batch_index))
        output_handle.flush()
        os.fsync(output_handle.fileno())
    os.replace(temporary, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "cache/train/dflash/qwen3_8b_target_generated_screen/tokenized.arrow"
        ),
    )
    parser.add_argument("--endpoint", default="http://localhost:8100/v1")
    parser.add_argument("--model")
    parser.add_argument("--num-samples", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--max-retries", type=int, default=5)
    args = parser.parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive.")
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be positive.")
    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive.")
    if args.max_retries < 0:
        raise ValueError("--max-retries cannot be negative.")

    client = openai.OpenAI(
        base_url=args.endpoint,
        api_key="EMPTY",
        max_retries=0,
    )
    model = args.model or client.models.list().data[0].id
    source_rows, schema = _count_rows(args.input)
    num_samples = min(args.num_samples, source_rows)
    num_shards = math.ceil(num_samples / args.shard_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shards_dir = args.output.parent / f"{args.output.stem}.shards"
    manifest = {
        "input": str(args.input.resolve()),
        "input_size": args.input.stat().st_size,
        "input_mtime_ns": args.input.stat().st_mtime_ns,
        "output": str(args.output.resolve()),
        "endpoint": args.endpoint,
        "model": model,
        "num_samples": num_samples,
        "max_new_tokens": args.max_new_tokens,
        "shard_size": args.shard_size,
    }
    _prepare_shards_dir(
        shards_dir=shards_dir,
        manifest=manifest,
        resume=args.resume,
    )

    started = time.monotonic()
    completed_rows = 0
    with tqdm(total=num_samples, desc="target-generate") as progress:
        for shard_index, rows in _iter_row_shards(
            args.input,
            limit=num_samples,
            shard_size=args.shard_size,
        ):
            path = _shard_path(shards_dir, shard_index)
            expected_rows = len(rows)
            if path.exists():
                existing_rows = _arrow_row_count(path)
                if existing_rows != expected_rows:
                    raise ValueError(
                        f"Incomplete shard {path}: expected {expected_rows} rows, "
                        f"found {existing_rows}."
                    )
                completed_rows += existing_rows
                progress.update(existing_rows)
                continue

            generated: list[dict[str, Any] | None] = [None] * expected_rows
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(
                        _generate_one,
                        row,
                        endpoint=args.endpoint,
                        model=model,
                        max_new_tokens=args.max_new_tokens,
                        timeout=args.request_timeout,
                        max_retries=args.max_retries,
                    ): index
                    for index, row in enumerate(rows)
                }
                for future in as_completed(futures):
                    generated[futures[future]] = future.result()
                    progress.update()
            output_rows = [row for row in generated if row is not None]
            if len(output_rows) != expected_rows:
                raise RuntimeError(
                    f"Shard {shard_index} generated {len(output_rows)} of "
                    f"{expected_rows} rows."
                )
            _write_rows_atomic(path, output_rows, schema)
            completed_rows += len(output_rows)

    if completed_rows != num_samples:
        raise RuntimeError(
            f"Generated {completed_rows} rows, expected {num_samples}."
        )
    _merge_shards(
        shards_dir=shards_dir,
        output=args.output,
        schema=schema,
        num_shards=num_shards,
    )
    output_rows = _arrow_row_count(args.output)
    if output_rows != num_samples:
        raise RuntimeError(
            f"Merged output has {output_rows} rows, expected {num_samples}."
        )
    elapsed = time.monotonic() - started
    print(
        f"Wrote {output_rows} target-generated samples to {args.output} "
        f"in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
