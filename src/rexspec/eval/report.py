"""Evaluation output writers."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from rexspec.backends.base import GenerationResult
from rexspec.config.schema import EvalConfig
from rexspec.eval.metrics import EvalMetrics


class ReportWriter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_config(self, config: EvalConfig) -> None:
        self.write_json("config.json", _to_jsonable(config))

    def write_results_jsonl(self, name: str, results: list[GenerationResult]) -> None:
        path = self.output_dir / name
        with path.open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(_result_to_dict(result), ensure_ascii=False) + "\n")

    def write_traces_jsonl(self, name: str, results: list[GenerationResult]) -> None:
        path = self.output_dir / name
        with path.open("w", encoding="utf-8") as handle:
            for result in results:
                if result.trace is not None:
                    handle.write(json.dumps(result.trace.to_dict(), ensure_ascii=False) + "\n")

    def write_metrics(self, metrics: EvalMetrics, *, name: str = "metrics.json") -> None:
        self.write_json(name, metrics.to_dict())

    def write_json(self, name: str, payload: dict[str, Any]) -> None:
        path = self.output_dir / name
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def write_markdown_report(self, payload: dict[str, Any], *, name: str = "report.md") -> None:
        lines = [
            "# RexSpec Evaluation Report",
            "",
            f"- Run: `{payload.get('run_name', 'unknown')}`",
            f"- Benchmark: `{payload.get('benchmark', 'unknown')}`",
            f"- Target model: `{payload.get('target_model', 'unknown')}`",
            "",
        ]
        if "baseline" in payload:
            lines.extend(_metrics_section("Baseline", payload["baseline"]))
        if "speculative" in payload:
            lines.extend(_metrics_section("Speculative", payload["speculative"]))
        if "comparison" in payload:
            lines.extend(_metrics_section("Comparison", payload["comparison"]))
        (self.output_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _result_to_dict(result: GenerationResult) -> dict[str, Any]:
    payload = asdict(result)
    if result.trace is not None:
        payload["trace"] = result.trace.to_dict()
    return payload


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    return value


def _metrics_section(title: str, metrics: dict[str, Any]) -> list[str]:
    lines = [f"## {title}", ""]
    for key, value in metrics.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return lines
