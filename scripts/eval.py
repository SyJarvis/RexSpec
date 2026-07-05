#!/usr/bin/env python
"""Run RexSpec evaluation."""

from __future__ import annotations

import argparse
import importlib
import json
import random


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RexSpec evaluation.")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run an eval config.")
    run_parser.add_argument("--config", required=True, help="Path to eval YAML/JSON config.")
    run_parser.add_argument(
        "--mode",
        choices=["baseline", "external_speculative", "integrated_speculative", "speculative", "compare"],
        default="compare",
        help="Evaluation mode.",
    )

    compare_parser = subparsers.add_parser("compare-results", help="Compare two completed eval runs.")
    compare_parser.add_argument("--baseline-dir", required=True, help="Baseline eval output directory.")
    compare_parser.add_argument("--speculative-dir", required=True, help="Speculative eval output directory.")
    compare_parser.add_argument("--output-dir", required=True, help="Comparison output directory.")

    parser.add_argument("--config", help="Path to eval YAML/JSON config.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "external_speculative", "integrated_speculative", "speculative", "compare"],
        default="compare",
        help="Evaluation mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backends_module = importlib.import_module("rexspec.backends")
    config_module = importlib.import_module("rexspec.config")
    eval_module = importlib.import_module("rexspec.eval")

    if args.command == "compare-results":
        summary = eval_module.compare_eval_dirs(
            args.baseline_dir,
            args.speculative_dir,
            args.output_dir,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"\nWrote RexSpec comparison outputs to: {args.output_dir}")
        return

    if args.command is None and args.config is None:
        raise SystemExit("error: --config is required unless using a subcommand.")

    config = config_module.load_eval_config(args.config)
    random.seed(config.project.seed)

    backend = backends_module.create_backend(config.backend)
    evaluator = eval_module.SpeculativeEvaluator(config, backend)
    summary = evaluator.run(args.mode)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote RexSpec evaluation outputs to: {config.project.output_dir}")


if __name__ == "__main__":
    main()
