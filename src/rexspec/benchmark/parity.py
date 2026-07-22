"""Greedy token-id parity gate for benchmark result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_token_results(path: str | Path) -> dict[str, list[int]]:
    results: dict[str, list[int]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            prompt_id = payload.get("prompt_id")
            token_ids = _extract_token_ids(payload)
            if prompt_id is None or token_ids is None:
                raise ValueError(
                    f"{path}:{line_number} must contain prompt_id and output token ids."
                )
            results[str(prompt_id)] = token_ids
    return results


def assert_greedy_token_parity(
    named_results: dict[str, dict[str, list[int]]],
    *,
    min_prompts: int = 8,
) -> list[str]:
    if len(named_results) < 2:
        raise ValueError("At least two backends are required for parity validation.")
    common_prompt_ids = set.intersection(
        *(set(results) for results in named_results.values())
    )
    ordered_prompt_ids = sorted(common_prompt_ids)
    if len(ordered_prompt_ids) < min_prompts:
        raise AssertionError(
            f"Only {len(ordered_prompt_ids)} common prompts; need at least {min_prompts}."
        )

    reference_name, reference_results = next(iter(named_results.items()))
    for prompt_id in ordered_prompt_ids:
        expected = reference_results[prompt_id]
        for backend_name, results in list(named_results.items())[1:]:
            actual = results[prompt_id]
            if actual != expected:
                mismatch = _first_mismatch(expected, actual)
                raise AssertionError(
                    f"Greedy token mismatch for {prompt_id}: {reference_name} vs "
                    f"{backend_name} at token {mismatch}; lengths "
                    f"{len(expected)} vs {len(actual)}."
                )
    return ordered_prompt_ids


def _extract_token_ids(payload: dict[str, Any]) -> list[int] | None:
    token_ids = payload.get("output_token_ids")
    raw = payload.get("raw_response") or {}
    if token_ids is None:
        token_ids = raw.get("output_ids")
    if token_ids is None:
        choices = raw.get("choices") or []
        token_ids = choices[0].get("token_ids") if choices else None
    if token_ids is None:
        return None
    return [int(token_id) for token_id in token_ids]


def _first_mismatch(expected: list[int], actual: list[int]) -> int:
    for index, (expected_id, actual_id) in enumerate(zip(expected, actual)):
        if expected_id != actual_id:
            return index
    return min(len(expected), len(actual))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        metavar="BACKEND=PATH",
        help="Benchmark JSONL result file; pass once per backend.",
    )
    parser.add_argument("--min-prompts", type=int, default=8)
    args = parser.parse_args(argv)

    named_results: dict[str, dict[str, list[int]]] = {}
    for value in args.result:
        backend, separator, path = value.partition("=")
        if not separator or not backend or not path:
            parser.error("--result must use BACKEND=PATH.")
        named_results[backend] = load_token_results(path)
    prompt_ids = assert_greedy_token_parity(
        named_results,
        min_prompts=args.min_prompts,
    )
    print(
        f"Greedy token parity passed for {len(prompt_ids)} prompts across "
        f"{', '.join(named_results)}."
    )


if __name__ == "__main__":
    main()
