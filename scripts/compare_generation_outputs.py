#!/usr/bin/env python
"""Compare token outputs from two RexSpec JSONL result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    baseline = _load(args.baseline)
    candidate = _load(args.candidate)
    common = sorted(set(baseline) & set(candidate))
    exact = 0
    prefix_tokens = 0
    compared_tokens = 0
    mismatches: list[str] = []
    for prompt_id in common:
        left = baseline[prompt_id]
        right = candidate[prompt_id]
        prefix = _common_prefix_length(left, right)
        prefix_tokens += prefix
        compared_tokens += max(len(left), len(right))
        if left == right:
            exact += 1
        else:
            mismatches.append(
                f"{prompt_id}: baseline={len(left)} candidate={len(right)} prefix={prefix}"
            )

    print(f"common_prompts={len(common)}")
    print(f"exact_prompts={exact}")
    print(f"exact_prompt_rate={exact / len(common) if common else 0.0:.6f}")
    print(
        "common_prefix_ratio="
        f"{prefix_tokens / compared_tokens if compared_tokens else 0.0:.6f}"
    )
    print(f"baseline_only={len(set(baseline) - set(candidate))}")
    print(f"candidate_only={len(set(candidate) - set(baseline))}")
    for mismatch in mismatches[:10]:
        print(mismatch)


def _load(path: Path) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[str(row["prompt_id"])] = [
                int(token) for token in row.get("output_token_ids", [])
            ]
    return rows


def _common_prefix_length(left: list[int], right: list[int]) -> int:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return index
    return min(len(left), len(right))


if __name__ == "__main__":
    main()
