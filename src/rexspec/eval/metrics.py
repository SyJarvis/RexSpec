"""Evaluation metric aggregation."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any

from rexspec.backends.base import GenerationResult


@dataclass(slots=True)
class EvalMetrics:
    num_prompts: int
    prompt_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    latency_mean: float | None
    latency_p50: float | None
    latency_p95: float | None
    output_tps: float | None
    total_tps: float | None
    acceptance_rate: float | None = None
    average_accepted_tokens: float | None = None
    avg_acceptance_length: float | None = None
    avg_advance_length: float | None = None
    target_forward_count: int | None = None
    target_forwards_per_output_token: float | None = None
    speedup_vs_baseline: float | None = None
    quality_score: float | None = None
    benchmark_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_results(results: list[GenerationResult]) -> EvalMetrics:
    latencies = [result.latency_s for result in results]
    prompt_tokens = _sum_optional(result.prompt_tokens for result in results)
    output_tokens = _sum_optional(result.output_tokens for result in results)
    total_tokens = _sum_optional(result.total_tokens for result in results)
    total_latency = sum(latencies)
    accepted = _sum_optional(
        result.trace.accepted_tokens
        for result in results
        if result.trace is not None and result.trace.accepted_tokens is not None
    )
    proposed = _sum_optional(
        result.trace.proposed_tokens
        for result in results
        if result.trace is not None and result.trace.proposed_tokens is not None
    )
    steps = _sum_optional(
        result.trace.steps
        for result in results
        if result.trace is not None and result.trace.steps is not None
    )
    target_forward_count = _sum_optional(
        result.backend_metrics.get("target_forward_count")
        for result in results
        if result.backend_metrics.get("target_forward_count") is not None
    )
    avg_acceptance_length = (accepted / steps) if accepted is not None and steps not in {None, 0} else None

    return EvalMetrics(
        num_prompts=len(results),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        latency_mean=statistics.fmean(latencies) if latencies else None,
        latency_p50=_percentile(latencies, 50),
        latency_p95=_percentile(latencies, 95),
        output_tps=(output_tokens / total_latency) if output_tokens is not None and total_latency > 0 else None,
        total_tps=(total_tokens / total_latency) if total_tokens is not None and total_latency > 0 else None,
        acceptance_rate=(accepted / proposed) if accepted is not None and proposed not in {None, 0} else None,
        average_accepted_tokens=avg_acceptance_length,
        avg_acceptance_length=avg_acceptance_length,
        avg_advance_length=(
            (accepted + steps) / steps
            if accepted is not None and steps not in {None, 0}
            else None
        ),
        target_forward_count=target_forward_count,
        target_forwards_per_output_token=(
            target_forward_count / output_tokens
            if target_forward_count is not None and output_tokens not in {None, 0}
            else None
        ),
    )


def compare_metrics(baseline: EvalMetrics, speculative: EvalMetrics) -> dict[str, Any]:
    speedup = None
    if baseline.output_tps and speculative.output_tps:
        speedup = speculative.output_tps / baseline.output_tps
    spec_dict = speculative.to_dict()
    spec_dict["speedup_vs_baseline"] = speedup
    return {
        "baseline": baseline.to_dict(),
        "speculative": spec_dict,
        "comparison": {
            "speedup_vs_baseline": speedup,
            "output_tps_delta": _delta(speculative.output_tps, baseline.output_tps),
            "latency_mean_delta": _delta(speculative.latency_mean, baseline.latency_mean),
        },
    }


def _sum_optional(values) -> int | None:
    values_list = [value for value in values if value is not None]
    if not values_list:
        return None
    return int(sum(values_list))


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = round((percentile / 100) * (len(ordered) - 1))
    return ordered[index]


def _delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right
