#!/usr/bin/env python3
"""Measure per-position DFlash KL and top-1 quality on fixed token sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from rexspec.models.dflash.base import extract_context_feature
from rexspec.reference.dflash_base.qwen3 import DFlashBaseDraftModel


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


def _select_anchors(
    prompt_len: int,
    sequence_length: int,
    block_size: int,
    count: int,
) -> list[int]:
    first = max(prompt_len - 1, 0)
    last = sequence_length - block_size
    if last < first:
        return []
    candidates = list(range(first, last + 1))
    if len(candidates) <= count:
        return candidates
    return [
        candidates[round(index * (len(candidates) - 1) / (count - 1))]
        for index in range(count)
    ]


def _draft_metrics(
    *,
    draft: DFlashBaseDraftModel,
    target: Any,
    target_hidden: torch.Tensor,
    verifier_hidden: torch.Tensor,
    token_ids: torch.Tensor,
    anchor: int,
    block_size: int,
) -> dict[str, list[float]]:
    context_hidden = target_hidden[:anchor].unsqueeze(0)
    draft_ids = torch.full(
        (block_size,),
        int(draft.mask_token_id),
        dtype=torch.long,
        device=token_ids.device,
    )
    draft_ids[0] = token_ids[anchor]
    position_ids = torch.arange(
        anchor + block_size,
        dtype=torch.long,
        device=token_ids.device,
    ).unsqueeze(0)
    noise_embedding = target.model.embed_tokens(draft_ids).unsqueeze(0)
    draft_hidden = draft(
        target_hidden=context_hidden,
        noise_embedding=noise_embedding,
        position_ids=position_ids,
        use_cache=False,
    )
    student_logits = target.lm_head(draft_hidden[:, 1:block_size]).float()
    teacher_logits = target.lm_head(
        verifier_hidden[anchor : anchor + block_size - 1].unsqueeze(0)
    ).float()
    teacher_probs = teacher_logits.softmax(dim=-1)
    student_log_probs = student_logits.log_softmax(dim=-1)
    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
    ).sum(dim=-1)[0]
    student_top1 = student_logits.argmax(dim=-1)[0]
    teacher_top1 = teacher_logits.argmax(dim=-1)[0]
    dataset_tokens = token_ids[anchor + 1 : anchor + block_size]
    top1_match = student_top1.eq(teacher_top1)
    dataset_teacher_match = dataset_tokens.eq(teacher_top1)
    return {
        "kl": kl.tolist(),
        "top1_match": top1_match.float().tolist(),
        "dataset_teacher_match": dataset_teacher_match.float().tolist(),
    }


def _aggregate(
    values: dict[str, list[list[float]]],
    block_size: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {"num_blocks": len(values["kl"]), "positions": []}
    cumulative_alive = [True] * len(values["top1_match"])
    for position in range(block_size - 1):
        kl_values = [row[position] for row in values["kl"]]
        matches = [bool(row[position]) for row in values["top1_match"]]
        dataset_matches = [
            bool(row[position]) for row in values["dataset_teacher_match"]
        ]
        cumulative_alive = [
            alive and match
            for alive, match in zip(cumulative_alive, matches)
        ]
        output["positions"].append(
            {
                "position": position + 1,
                "mean_kl": sum(kl_values) / len(kl_values),
                "top1_match": sum(matches) / len(matches),
                "survival": sum(cumulative_alive) / len(cumulative_alive),
                "dataset_token_is_teacher_top1": (
                    sum(dataset_matches) / len(dataset_matches)
                ),
            }
        )
    output["mean_kl"] = sum(
        position["mean_kl"] for position in output["positions"]
    ) / len(output["positions"])
    output["mean_top1_match"] = sum(
        position["top1_match"] for position in output["positions"]
    ) / len(output["positions"])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-model",
        default="/home/runke.zhong/research/models/Qwen3-8B",
    )
    parser.add_argument(
        "--draft-model",
        action="append",
        required=True,
        help="Draft model path; may be repeated",
    )
    parser.add_argument(
        "--label",
        action="append",
        required=True,
        help="Label matching each --draft-model",
    )
    parser.add_argument(
        "--tokenized",
        type=Path,
        default=Path(
            "cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow"
        ),
    )
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--anchors-per-sample", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/2026-07-20_DFlash根因验证/training_position_quality.json"
        ),
    )
    args = parser.parse_args()
    if len(args.draft_model) != len(args.label):
        parser.error("--draft-model and --label counts must match")

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        dtype=dtype,
        attn_implementation=args.attention_backend,
        trust_remote_code=True,
    ).to(device)
    target.eval()
    drafts = {
        label: DFlashBaseDraftModel.from_pretrained(path, torch_dtype=dtype)
        .to(device)
        .eval()
        for label, path in zip(args.label, args.draft_model)
    }
    layer_ids = next(iter(drafts.values())).target_layer_ids
    raw_values = {
        label: {"kl": [], "top1_match": [], "dataset_teacher_match": []}
        for label in drafts
    }
    rows = _read_first_rows(args.tokenized, args.num_samples)

    with torch.inference_mode():
        for row in rows:
            ids = list(row["input_ids"][: args.max_length])
            token_ids = torch.tensor(ids, dtype=torch.long, device=device)
            anchors = _select_anchors(
                int(row["prompt_len"]),
                len(ids),
                args.block_size,
                args.anchors_per_sample,
            )
            if not anchors:
                continue
            output = target(
                input_ids=token_ids.unsqueeze(0),
                output_hidden_states=True,
                use_cache=False,
            )
            target_hidden = extract_context_feature(
                output.hidden_states,
                layer_ids,
            )[0]
            verifier_hidden = output.hidden_states[-1][0]
            for anchor in anchors:
                for label, draft in drafts.items():
                    metrics = _draft_metrics(
                        draft=draft,
                        target=target,
                        target_hidden=target_hidden,
                        verifier_hidden=verifier_hidden,
                        token_ids=token_ids,
                        anchor=anchor,
                        block_size=args.block_size,
                    )
                    for key, value in metrics.items():
                        raw_values[label][key].append(value)

    result = {
        "config": {
            "target_model": args.target_model,
            "draft_models": dict(zip(args.label, args.draft_model)),
            "tokenized": str(args.tokenized),
            "num_samples": args.num_samples,
            "anchors_per_sample": args.anchors_per_sample,
            "max_length": args.max_length,
            "block_size": args.block_size,
        },
        "models": {
            label: _aggregate(values, args.block_size)
            for label, values in raw_values.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Wrote position diagnostics to {args.output}")


if __name__ == "__main__":
    main()
