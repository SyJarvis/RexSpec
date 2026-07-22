from __future__ import annotations

import json

import pytest

from rexspec.benchmark.parity import (
    assert_greedy_token_parity,
    load_token_results,
)


def test_load_token_results_supports_all_backend_shapes(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    payloads = [
        {"prompt_id": "a", "output_token_ids": [1, 2]},
        {"prompt_id": "b", "raw_response": {"output_ids": [3, 4]}},
        {
            "prompt_id": "c",
            "raw_response": {"choices": [{"token_ids": [5, 6]}]},
        },
    ]
    path.write_text(
        "".join(json.dumps(payload) + "\n" for payload in payloads),
        encoding="utf-8",
    )

    assert load_token_results(path) == {
        "a": [1, 2],
        "b": [3, 4],
        "c": [5, 6],
    }


def test_assert_greedy_token_parity_passes_common_prompts() -> None:
    prompt_results = {"p0": [1, 2], "p1": [3, 4]}

    prompt_ids = assert_greedy_token_parity(
        {
            "transformers": prompt_results,
            "sglang": dict(prompt_results),
            "vllm": dict(prompt_results),
        },
        min_prompts=2,
    )

    assert prompt_ids == ["p0", "p1"]


def test_assert_greedy_token_parity_reports_first_mismatch() -> None:
    with pytest.raises(AssertionError, match=r"p0.*at token 1"):
        assert_greedy_token_parity(
            {
                "transformers": {"p0": [1, 2]},
                "sglang": {"p0": [1, 3]},
            },
            min_prompts=1,
        )
