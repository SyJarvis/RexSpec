"""Compare completed baseline and speculative eval runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rexspec.eval.report import ReportWriter


def compare_eval_dirs(
    baseline_dir: str | Path,
    speculative_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compare two completed RexSpec eval output directories."""

    baseline_path = Path(baseline_dir)
    speculative_path = Path(speculative_dir)
    output_path = Path(output_dir)

    baseline_metrics = _read_json(baseline_path / "metrics.json")
    speculative_metrics = _read_json(speculative_path / "metrics.json")
    baseline_config = _read_optional_json(baseline_path / "config.json")
    speculative_config = _read_optional_json(speculative_path / "config.json")

    comparison = build_comparison_payload(
        baseline_metrics=baseline_metrics,
        speculative_metrics=speculative_metrics,
        baseline_config=baseline_config,
        speculative_config=speculative_config,
    )

    writer = ReportWriter(output_path)
    writer.write_json("comparison.json", comparison)
    return comparison


def build_comparison_payload(
    *,
    baseline_metrics: dict[str, Any],
    speculative_metrics: dict[str, Any],
    baseline_config: dict[str, Any] | None = None,
    speculative_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    baseline_project = (baseline_config or {}).get("project", {})
    speculative_project = (speculative_config or {}).get("project", {})
    benchmark = (
        (speculative_config or {}).get("benchmark", {}).get("name")
        or (baseline_config or {}).get("benchmark", {}).get("name")
        or "unknown"
    )
    target_model = (
        (speculative_config or {}).get("backend", {}).get("target_model")
        or (baseline_config or {}).get("backend", {}).get("target_model")
        or "unknown"
    )
    method = (speculative_config or {}).get("method", {}).get("name", "speculative")

    speculative_with_speedup = dict(speculative_metrics)
    speculative_with_speedup["speedup_vs_baseline"] = _ratio(
        speculative_metrics.get("output_tps"),
        baseline_metrics.get("output_tps"),
    )

    return {
        "run_name": f"{baseline_project.get('name', 'baseline')}_vs_{speculative_project.get('name', method)}",
        "benchmark": benchmark,
        "target_model": target_model,
        "method": method,
        "baseline_dir": baseline_project.get("output_dir"),
        "speculative_dir": speculative_project.get("output_dir"),
        "baseline": baseline_metrics,
        "speculative": speculative_with_speedup,
        "comparison": {
            "speedup_vs_baseline": speculative_with_speedup["speedup_vs_baseline"],
            "total_tps_speedup": _ratio(
                speculative_metrics.get("total_tps"),
                baseline_metrics.get("total_tps"),
            ),
            "latency_mean_ratio": _ratio(
                speculative_metrics.get("latency_mean"),
                baseline_metrics.get("latency_mean"),
            ),
            "latency_mean_reduction": _relative_reduction(
                baseline_metrics.get("latency_mean"),
                speculative_metrics.get("latency_mean"),
            ),
            "output_token_delta": _delta(
                speculative_metrics.get("output_tokens"),
                baseline_metrics.get("output_tokens"),
            ),
            "total_token_delta": _delta(
                speculative_metrics.get("total_tokens"),
                baseline_metrics.get("total_tokens"),
            ),
        },
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _read_json(path)


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return float(numerator) / float(denominator)


def _delta(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _relative_reduction(baseline: Any, speculative: Any) -> float | None:
    if baseline in {None, 0} or speculative is None:
        return None
    return (float(baseline) - float(speculative)) / float(baseline)
