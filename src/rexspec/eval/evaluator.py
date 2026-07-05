"""Speculative evaluation orchestration."""

from __future__ import annotations

from typing import Literal

from rexspec.backends.base import (
    BackendRunContext,
    GenerationRequest,
    GenerationResult,
    InferenceBackend,
    SpeculativeGenerationRequest,
)
from rexspec.config.schema import EvalConfig
from rexspec.data import BenchmarkSample, load_benchmark
from rexspec.eval.metrics import aggregate_results, compare_metrics
from rexspec.eval.report import ReportWriter


RunMode = Literal["baseline", "external_speculative", "integrated_speculative", "speculative", "compare"]


class SpeculativeEvaluator:
    def __init__(self, config: EvalConfig, backend: InferenceBackend) -> None:
        self.config = config
        self.backend = backend
        self.samples = load_benchmark(config.benchmark, seed=config.project.seed)
        self.writer = ReportWriter(config.project.output_dir)

    def run(self, mode: RunMode) -> dict:
        self.writer.write_config(self.config)
        context = BackendRunContext(
            output_dir=self.config.project.output_dir,
            seed=self.config.project.seed,
            collect_artifacts=bool(self.config.backend.data.get("collect_artifacts", False)),
        )
        self.backend.prepare(context)
        self.backend.start()
        self.backend.health_check()
        try:
            if mode == "baseline":
                baseline_results = self.run_baseline()
                metrics = aggregate_results(baseline_results)
                self.writer.write_results_jsonl("baseline_results.jsonl", baseline_results)
                self.writer.write_traces_jsonl("traces.jsonl", baseline_results)
                self.writer.write_metrics(metrics)
                payload = self._report_payload({"baseline": metrics.to_dict()})
                return payload

            if mode in {"external_speculative", "integrated_speculative", "speculative"}:
                spec_results = self.run_speculative()
                metrics = aggregate_results(spec_results)
                self.writer.write_results_jsonl("speculative_results.jsonl", spec_results)
                self.writer.write_traces_jsonl("traces.jsonl", spec_results)
                self.writer.write_metrics(metrics)
                payload = self._report_payload({"speculative": metrics.to_dict()})
                return payload

            if mode == "compare":
                baseline_results = self.run_baseline()
                spec_results = self.run_speculative()
                baseline_metrics = aggregate_results(baseline_results)
                spec_metrics = aggregate_results(spec_results)
                comparison = compare_metrics(baseline_metrics, spec_metrics)
                self.writer.write_results_jsonl("baseline_results.jsonl", baseline_results)
                self.writer.write_results_jsonl("speculative_results.jsonl", spec_results)
                self.writer.write_traces_jsonl("traces.jsonl", [*baseline_results, *spec_results])
                self.writer.write_json("comparison.json", comparison)
                self.writer.write_metrics(spec_metrics)
                payload = self._report_payload(comparison)
                return payload

            raise ValueError(f"Unsupported eval mode: {mode}")
        finally:
            self.backend.close()

    def run_baseline(self) -> list[GenerationResult]:
        results = []
        for sample in self._iter_samples("baseline"):
            results.append(self.backend.generate(self._generation_request(sample)))
        return results

    def run_speculative(self) -> list[GenerationResult]:
        results = []
        for sample in self._iter_samples("speculative"):
            results.append(self.backend.generate_speculative(self._speculative_request(sample)))
        return results

    def _iter_samples(self, label: str):
        if not self.config.backend.data.get("show_progress", False):
            return self.samples
        from tqdm.auto import tqdm

        return tqdm(self.samples, desc=label, unit="sample")

    def _generation_request(self, sample: BenchmarkSample) -> GenerationRequest:
        generation = self.config.generation
        backend = self.config.backend
        return GenerationRequest(
            prompt=sample.prompt,
            prompt_id=sample.prompt_id,
            model=backend.target_model,
            max_tokens=generation.max_tokens,
            temperature=generation.temperature,
            top_p=generation.top_p,
            stop=generation.stop,
            messages=sample.messages,
            metadata=sample.metadata,
        )

    def _speculative_request(self, sample: BenchmarkSample) -> SpeculativeGenerationRequest:
        generation = self.config.generation
        backend = self.config.backend
        method = self.config.method
        method_config = dict(method.config)
        if method.runner is not None:
            method_config.setdefault("runner", method.runner)
        if method.draft_checkpoint is not None:
            method_config.setdefault("draft_checkpoint", method.draft_checkpoint)
        return SpeculativeGenerationRequest(
            prompt=sample.prompt,
            prompt_id=sample.prompt_id,
            target_model=backend.target_model,
            method_name=method.name,
            integration_type=method.integration_type,
            candidate_type=method.candidate_type,
            max_tokens=generation.max_tokens,
            temperature=generation.temperature,
            top_p=generation.top_p,
            stop=generation.stop,
            messages=sample.messages,
            method_config=method_config,
            backend_config=method.backend_config,
            metadata=sample.metadata,
        )

    def _report_payload(self, payload: dict) -> dict:
        return {
            "run_name": self.config.project.name,
            "benchmark": self.config.benchmark.name,
            "target_model": self.config.backend.target_model,
            "method": self.config.method.name,
            **payload,
        }
