#!/usr/bin/env python3
"""Compare online-vLLM and Transformers target signals on identical tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from rexspec.models.dflash.base import extract_context_feature
from rexspec.train.dflash import (
    _VLLMOnlineHiddenStateSource,
)


def _tensor_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    actual_f = actual.float()
    expected_f = expected.float()
    delta = actual_f - expected_f
    return {
        "mean_abs": float(delta.abs().mean().item()),
        "max_abs": float(delta.abs().max().item()),
        "rmse": float(delta.square().mean().sqrt().item()),
        "cosine": float(
            F.cosine_similarity(
                actual_f.reshape(1, -1),
                expected_f.reshape(1, -1),
            ).item()
        ),
    }


def _mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return mean(row[key] for row in rows)


def _read_first_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    import pyarrow.ipc as ipc

    rows: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            for batch_index in range(reader.num_record_batches):
                remaining = limit - len(rows)
                batch = reader.get_batch(batch_index).slice(0, remaining)
                for row in batch.to_pylist():
                    rows.append(row)
                    if len(rows) >= limit:
                        return rows
    return rows


def diagnose(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    layer_ids = args.target_layer_ids
    rows = _read_first_rows(args.tokenized, args.num_samples)
    entries = []
    for sample_index, row in enumerate(rows):
        entries.append(
            {
                **row,
                "sample_index": sample_index,
                "input_ids": list(row["input_ids"][: args.max_length]),
            }
        )

    source = _VLLMOnlineHiddenStateSource(
        index=entries,
        endpoint=args.endpoint,
        model=None,
        hidden_states_dir=args.work_dir,
        include_verifier_last_layer=True,
        on_generate="delete",
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        target_layer_ids=layer_ids,
    )
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        dtype=dtype,
        attn_implementation=args.attention_backend,
        trust_remote_code=True,
    ).to(device)
    target.eval()
    lm_head = target.get_output_embeddings()

    sample_results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for entry in entries:
            online = source.load(
                entry,
                device=device,
                dtype=dtype,
                torch_module=torch,
            )
            input_ids = torch.tensor(
                [entry["input_ids"]],
                dtype=torch.long,
                device=device,
            )
            offline_output = target(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            offline_context = extract_context_feature(
                offline_output.hidden_states,
                layer_ids,
            )[0]
            offline_verifier = offline_output.hidden_states[-1][0]
            online_context = online["target_hidden"]
            online_verifier = online["verifier_last_hidden"]

            hidden_size = int(offline_verifier.shape[-1])
            layer_results = {}
            for layer_index, layer_id in enumerate(layer_ids):
                start = layer_index * hidden_size
                end = start + hidden_size
                actual_layer = online_context[:, start:end]
                expected_layer = offline_output.hidden_states[layer_id + 1][0]
                layer_results[str(layer_id)] = _tensor_metrics(
                    actual_layer,
                    expected_layer,
                )

            online_logits = lm_head(online_verifier).float()
            offline_logits = lm_head(offline_verifier).float()
            online_top1 = online_logits.argmax(dim=-1)
            offline_top1 = offline_logits.argmax(dim=-1)
            top1_agreement = float(
                (online_top1 == offline_top1).float().mean().item()
            )
            sample_results.append(
                {
                    "sample_index": entry["sample_index"],
                    "sample_id": entry["sample_id"],
                    "sequence_length": len(entry["input_ids"]),
                    "context": _tensor_metrics(online_context, offline_context),
                    "verifier": _tensor_metrics(
                        online_verifier,
                        offline_verifier,
                    ),
                    "verifier_top1_agreement": top1_agreement,
                    "layers": layer_results,
                }
            )

    summary = {
        "num_samples": len(sample_results),
        "num_tokens": sum(row["sequence_length"] for row in sample_results),
        "context": {
            key: _mean_metric([row["context"] for row in sample_results], key)
            for key in ("mean_abs", "max_abs", "rmse", "cosine")
        },
        "verifier": {
            key: _mean_metric([row["verifier"] for row in sample_results], key)
            for key in ("mean_abs", "max_abs", "rmse", "cosine")
        },
        "verifier_top1_agreement": mean(
            row["verifier_top1_agreement"] for row in sample_results
        ),
        "layers": {
            str(layer_id): {
                key: _mean_metric(
                    [row["layers"][str(layer_id)] for row in sample_results],
                    key,
                )
                for key in ("mean_abs", "max_abs", "rmse", "cosine")
            }
            for layer_id in layer_ids
        },
    }
    return {
        "config": {
            "target_model": args.target_model,
            "tokenized": str(args.tokenized),
            "endpoint": args.endpoint,
            "target_layer_ids": layer_ids,
            "num_samples": args.num_samples,
            "max_length": args.max_length,
            "dtype": args.dtype,
            "attention_backend": args.attention_backend,
        },
        "summary": summary,
        "samples": sample_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-model",
        default="/home/runke.zhong/research/models/Qwen3-8B",
    )
    parser.add_argument(
        "--tokenized",
        type=Path,
        default=Path(
            "cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow"
        ),
    )
    parser.add_argument("--endpoint", default="http://localhost:8100/v1")
    parser.add_argument(
        "--target-layer-ids",
        type=lambda value: [int(item) for item in value.split(",")],
        default=[1, 9, 17, 25, 33],
    )
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("outputs/diagnostics/hidden_parity_tmp"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/2026-07-20_DFlash根因验证/hidden_state_parity.json"
        ),
    )
    args = parser.parse_args()

    result = diagnose(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote parity diagnostics to {args.output}")


if __name__ == "__main__":
    main()
