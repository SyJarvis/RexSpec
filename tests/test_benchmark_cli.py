#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


REXSPEC_ROOT = Path(__file__).resolve().parents[1]


def load_benchmark_script():
    script_path = REXSPEC_ROOT / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("rexspec_benchmark_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


from rexspec import model_hub


class BenchmarkCliTest(unittest.TestCase):
    def test_builds_speculative_eval_config_from_cli_args(self) -> None:
        benchmark = load_benchmark_script()
        original_download = model_hub.download_huggingface
        model_hub.download_huggingface = lambda repo_id: f"/hf-cache/{repo_id}"
        args = argparse.Namespace(
            backend="transformers",
            model="Qwen/Qwen3-8B",
            spec_algo="dflash",
            spec_model="Qwen/Qwen3-8B-DFlash-b16",
            dataset="gsm8k",
            attention_backend="sdpa",
            draft_tokens=16,
            max_samples=2,
            max_tokens=32,
            output_dir=None,
            device="cpu",
            dtype="float32",
            temperature=0.0,
            top_p=1.0,
            seed=123,
            model_hub=None,
        )

        try:
            config = benchmark._build_eval_config(args)
        finally:
            model_hub.download_huggingface = original_download

        self.assertEqual(config.backend.type, "transformers")
        self.assertEqual(config.backend.target_model, "/hf-cache/Qwen/Qwen3-8B")
        self.assertEqual(config.backend.draft_model, "/hf-cache/Qwen/Qwen3-8B-DFlash-b16")
        self.assertEqual(config.backend.attn_implementation, "sdpa")
        self.assertTrue(config.backend.data["show_progress"])
        self.assertEqual(config.benchmark.name, "gsm8k")
        self.assertEqual(config.benchmark.max_samples, 2)
        self.assertEqual(config.generation.max_tokens, 32)
        self.assertEqual(config.method.name, "dflash")
        self.assertEqual(config.method.config["block_size"], 16)
        self.assertEqual(benchmark._mode_for_args(args), "speculative")

    def test_resolve_model_path_prefers_existing_local_path(self) -> None:
        original_download = model_hub.download_huggingface
        model_hub.download_huggingface = lambda repo_id: self.fail("should not download local paths")
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                self.assertEqual(
                    model_hub.resolve_model_path(tmpdir, model_hub="huggingface"),
                    tmpdir,
                )
            finally:
                model_hub.download_huggingface = original_download

    def test_model_hub_cli_overrides_env(self) -> None:
        calls = []
        original_hf = model_hub.download_huggingface
        original_ms = model_hub.download_modelscope
        model_hub.download_huggingface = lambda repo_id: calls.append(("hf", repo_id)) or "/hf"
        model_hub.download_modelscope = lambda model_id: calls.append(("ms", model_id)) or "/ms"
        old_value = os.environ.get("MODEL_HUB")
        os.environ["MODEL_HUB"] = "modelscope"
        try:
            self.assertEqual(
                model_hub.resolve_model_path("Qwen/Qwen3-8B", model_hub="huggingface"),
                "/hf",
            )
        finally:
            model_hub.download_huggingface = original_hf
            model_hub.download_modelscope = original_ms
            if old_value is None:
                os.environ.pop("MODEL_HUB", None)
            else:
                os.environ["MODEL_HUB"] = old_value
        self.assertEqual(calls, [("hf", "Qwen/Qwen3-8B")])

    def test_summary_lines_include_core_metrics(self) -> None:
        benchmark = load_benchmark_script()
        lines = benchmark._summary_lines(
            {
                "run_name": "run",
                "benchmark": "gsm8k",
                "target_model": "target",
                "baseline": {"output_tps": 10.0, "output_tokens": 20},
                "speculative": {
                    "output_tps": 25.0,
                    "output_tokens": 20,
                    "acceptance_rate": 0.5,
                    "avg_acceptance_length": 1.5,
                },
                "comparison": {"speedup_vs_baseline": 2.5},
            }
        )

        self.assertIn("Baseline TPS: 10.000", lines)
        self.assertIn("Speculative TPS: 25.000", lines)
        self.assertIn("Acceptance rate: 50.00%", lines)
        self.assertIn("Avg acceptance length: 1.500", lines)
        self.assertIn("Speedup: 2.500x", lines)


if __name__ == "__main__":
    unittest.main()
