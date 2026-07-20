#!/usr/bin/env python3
"""Summarize per-position survival from RexSpec acceptance traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def analyze_trace(path: Path, max_position: int) -> dict[str, Any]:
    acceptance_lengths: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            trace = json.loads(line)
            acceptance_lengths.extend(
                int(step["accepted_draft_tokens"])
                for step in trace.get("per_step", [])
            )

    num_steps = len(acceptance_lengths)
    if not num_steps:
        raise ValueError(f"No acceptance steps found in {path}")

    positions = []
    previous_survivors = num_steps
    for position in range(1, max_position + 1):
        survivors = sum(length >= position for length in acceptance_lengths)
        survival = survivors / num_steps
        conditional_match = (
            survivors / previous_survivors if previous_survivors else 0.0
        )
        positions.append(
            {
                "position": position,
                "survivors": survivors,
                "survival_probability": survival,
                "conditional_match_probability": conditional_match,
            }
        )
        previous_survivors = survivors

    histogram = {
        str(length): acceptance_lengths.count(length)
        for length in range(max(acceptance_lengths) + 1)
    }
    return {
        "trace": str(path),
        "num_steps": num_steps,
        "avg_acceptance_length": sum(acceptance_lengths) / num_steps,
        "positions": positions,
        "histogram": histogram,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "traces",
        type=Path,
        nargs="+",
        help="One or more RexSpec traces.jsonl files",
    )
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--max-position", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/2026-07-20_DFlash根因验证/acceptance_survival.json"
        ),
    )
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.traces):
        parser.error("--labels must have the same length as traces")

    labels = args.labels or [path.parent.name for path in args.traces]
    analyses = {
        label: analyze_trace(path, args.max_position)
        for label, path in zip(labels, args.traces)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(analyses, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    header = "position " + " ".join(f"{label:>14}" for label in labels)
    print(header)
    for position in range(1, args.max_position + 1):
        values = [
            analyses[label]["positions"][position - 1]["survival_probability"]
            for label in labels
        ]
        print(
            f"{position:>8} "
            + " ".join(f"{value:>14.4f}" for value in values)
        )
    print(f"Wrote survival diagnostics to {args.output}")


if __name__ == "__main__":
    main()
