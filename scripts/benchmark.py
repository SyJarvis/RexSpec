#!/usr/bin/env python
"""Run a minimal RexSpec benchmark from CLI arguments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REXSPEC_ROOT = Path(__file__).resolve().parents[1]


from rexspec.backends import create_backend
from rexspec.config.schema import (
    BackendConfig,
    BenchmarkConfig,
    EvalConfig,
    GenerationConfig,
    MethodConfig,
    MetricsConfig,
    ProjectConfig,
)
from rexspec.eval import SpeculativeEvaluator
from rexspec.model_hub import resolve_model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal RexSpec benchmark.")
    parser.add_argument("--backend", default="transformers", choices=["transformers"])
    parser.add_argument("--model", required=True, help="Target model local path or repo id.")
    parser.add_argument("--spec-algo", choices=["dflash"], default=None)
    parser.add_argument("--spec-model", default=None, help="Draft model local path or repo id.")
    parser.add_argument(
        "--model-hub",
        choices=["huggingface", "hf", "modelscope", "ms"],
        default=None,
        help="Model download hub. Overrides MODEL_HUB. Local paths are used directly.",
    )
    parser.add_argument("--dataset", default="gsm8k")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--draft-tokens", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _slug(value: str | None) -> str:
    if not value:
        return "baseline"
    name = Path(value).name
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)


def _default_output_dir(args: argparse.Namespace) -> str:
    model_slug = _slug(args.model)
    spec_slug = _slug(args.spec_algo)
    return str(REXSPEC_ROOT / "outputs" / "benchmark" / f"{args.dataset}_{args.backend}_{model_slug}_{spec_slug}")


def _build_eval_config(args: argparse.Namespace) -> EvalConfig:
    target_model = resolve_model_path(args.model, model_hub=args.model_hub)
    draft_model = resolve_model_path(args.spec_model, model_hub=args.model_hub)
    if args.spec_algo == "dflash" and draft_model is None:
        raise ValueError("--spec-model is required when --spec-algo dflash is used.")

    output_dir = args.output_dir or _default_output_dir(args)
    method = MethodConfig()
    if args.spec_algo == "dflash":
        method = MethodConfig(
            name="dflash",
            family="external_drafter",
            candidate_type="block",
            draft_checkpoint=draft_model,
            requires_target_hidden_states=True,
            config={"block_size": args.draft_tokens},
        )

    return EvalConfig(
        project=ProjectConfig(
            name=Path(output_dir).name,
            output_dir=output_dir,
            seed=args.seed,
        ),
        backend=BackendConfig(
            type=args.backend,
            target_model=target_model,
            draft_model=draft_model,
            device=args.device,
            dtype=args.dtype,
            attn_implementation=args.attention_backend,
            tokenizer_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
            data={"show_progress": True},
        ),
        benchmark=BenchmarkConfig(
            name=args.dataset,
            max_samples=args.max_samples,
        ),
        generation=GenerationConfig(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        ),
        method=method,
        metrics=MetricsConfig(collect_trace=True),
    )


def _mode_for_args(args: argparse.Namespace) -> str:
    if args.spec_algo:
        return "speculative"
    return "baseline"


def _summary_lines(payload: dict) -> list[str]:
    lines = [
        f"Run: {payload.get('run_name')}",
        f"Benchmark: {payload.get('benchmark')}",
        f"Target model: {payload.get('target_model')}",
    ]
    baseline = payload.get("baseline")
    speculative = payload.get("speculative")
    comparison = payload.get("comparison")
    if baseline:
        lines.append(f"Baseline TPS: {_fmt(baseline.get('output_tps'))}")
        lines.append(f"Baseline generated tokens: {_fmt(baseline.get('output_tokens'))}")
    if speculative:
        lines.append(f"Speculative TPS: {_fmt(speculative.get('output_tps'))}")
        lines.append(f"Speculative generated tokens: {_fmt(speculative.get('output_tokens'))}")
        lines.append(f"Acceptance rate: {_fmt_percent(speculative.get('acceptance_rate'))}")
        lines.append(f"Avg acceptance length: {_fmt(speculative.get('avg_acceptance_length'))}")
    if comparison:
        lines.append(f"Speedup: {_fmt_x(comparison.get('speedup_vs_baseline'))}")
    return lines


def _print_summary(payload: dict) -> None:
    print("\n=== Benchmark Summary ===")
    for line in _summary_lines(payload):
        print(line)
    print("\n=== Raw Summary ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _fmt_percent(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2%}"


def _fmt_x(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}x"


def main() -> None:
    args = parse_args()
    config = _build_eval_config(args)
    backend = create_backend(config.backend)
    evaluator = SpeculativeEvaluator(config, backend)
    payload = evaluator.run(_mode_for_args(args))
    _print_summary(payload)
    print(f"\nWrote benchmark outputs to: {config.project.output_dir}")


if __name__ == "__main__":
    main()
