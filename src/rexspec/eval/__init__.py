"""Evaluation utilities."""

from rexspec.data import BenchmarkSample, load_benchmark
from .compare import build_comparison_payload, compare_eval_dirs
from .evaluator import SpeculativeEvaluator
from .metrics import EvalMetrics, aggregate_results, compare_metrics
from .report import ReportWriter
from .trace import EvalTrace

__all__ = [
    "BenchmarkSample",
    "EvalMetrics",
    "EvalTrace",
    "ReportWriter",
    "SpeculativeEvaluator",
    "aggregate_results",
    "build_comparison_payload",
    "compare_eval_dirs",
    "compare_metrics",
    "load_benchmark",
]
