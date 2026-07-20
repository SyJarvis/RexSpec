#!/usr/bin/env python
from __future__ import annotations

import unittest


from rexspec.backends.base import GenerationResult
from rexspec.eval.metrics import aggregate_results, compare_metrics
from rexspec.eval.trace import EvalTrace


class BenchmarkMetricsTest(unittest.TestCase):
    def test_aggregates_tps_and_acceptance_metrics(self) -> None:
        baseline = GenerationResult(
            prompt_id="p0",
            text="baseline",
            finish_reason=None,
            latency_s=2.0,
            prompt_tokens=4,
            output_tokens=10,
            total_tokens=14,
        )
        speculative = GenerationResult(
            prompt_id="p0",
            text="speculative",
            finish_reason=None,
            latency_s=1.0,
            prompt_tokens=4,
            output_tokens=10,
            total_tokens=14,
            backend_metrics={"target_forward_count": 3},
        )
        speculative.trace = EvalTrace(
            prompt_id="p0",
            method_name="dflash",
            integration_type="external_drafter",
            candidate_type="block",
            target_model="fake-target",
            output_tokens=10,
            latency_s=1.0,
            proposed_tokens=8,
            accepted_tokens=6,
            rejected_tokens=2,
            steps=2,
        )

        baseline_metrics = aggregate_results([baseline])
        speculative_metrics = aggregate_results([speculative])
        comparison = compare_metrics(baseline_metrics, speculative_metrics)

        self.assertEqual(baseline_metrics.output_tps, 5.0)
        self.assertEqual(speculative_metrics.output_tps, 10.0)
        self.assertEqual(speculative_metrics.acceptance_rate, 0.75)
        self.assertEqual(speculative_metrics.avg_acceptance_length, 3.0)
        self.assertEqual(speculative_metrics.avg_advance_length, 4.0)
        self.assertEqual(speculative_metrics.target_forward_count, 3)
        self.assertEqual(speculative_metrics.target_forwards_per_output_token, 0.3)
        self.assertEqual(comparison["comparison"]["speedup_vs_baseline"], 2.0)


if __name__ == "__main__":
    unittest.main()
