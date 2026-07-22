#!/usr/bin/env python
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rexspec.benchmark import cli as benchmark
from rexspec.data import BenchmarkSample


class BenchmarkModuleTest(unittest.TestCase):
    def test_parse_sglang_result_extracts_meta_tokens(self) -> None:
        sample = SimpleNamespace(prompt_id="p0")
        result = benchmark._parse_sglang_result(
            sample,
            "prompt",
            {
                "text": "answer",
                "meta_info": {
                    "prompt_tokens": 3,
                    "completion_tokens": 5,
                    "spec_accept_length": 2.5,
                    "spec_verify_ct": 4,
                },
            },
            1.25,
        )

        self.assertEqual(result.prompt_id, "p0")
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.output_tokens, 5)
        self.assertEqual(result.total_tokens, 8)

    def test_parse_sglang_result_extracts_output_token_ids(self) -> None:
        result = benchmark._parse_sglang_result(
            SimpleNamespace(prompt_id="p0"),
            "prompt",
            {"text": "answer", "output_ids": [10, 11]},
            1.25,
        )

        self.assertEqual(result.output_token_ids, [10, 11])

    def test_parse_vllm_result_extracts_usage_tokens(self) -> None:
        sample = SimpleNamespace(prompt_id="p0")
        result = benchmark._parse_vllm_result(
            sample,
            [{"role": "user", "content": "prompt"}],
            {
                "choices": [
                    {
                        "message": {"content": "answer"},
                        "finish_reason": "stop",
                        "token_ids": [10, 11],
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 5,
                    "total_tokens": 8,
                },
            },
            1.25,
        )

        self.assertEqual(result.prompt_id, "p0")
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.output_tokens, 5)
        self.assertEqual(result.total_tokens, 8)
        self.assertEqual(result.output_token_ids, [10, 11])

    def test_parse_prometheus_counters_and_add_vllm_metrics(self) -> None:
        before = benchmark._parse_prometheus_counters(
            """
            vllm:spec_decode_num_drafts_total{model_name="a"} 10
            vllm:spec_decode_num_draft_tokens_total{model_name="a"} 160
            vllm:spec_decode_num_accepted_tokens_total{model_name="a"} 12
            """,
            benchmark._VLLM_SPEC_COUNTERS,
        )
        after = benchmark._parse_prometheus_counters(
            """
            vllm:spec_decode_num_drafts_total{model_name="a"} 14
            vllm:spec_decode_num_draft_tokens_total{model_name="a"} 224
            vllm:spec_decode_num_accepted_tokens_total{model_name="a"} 22
            """,
            benchmark._VLLM_SPEC_COUNTERS,
        )
        metrics: dict[str, object] = {}

        benchmark._add_vllm_spec_metrics(metrics, before, after)

        self.assertEqual(metrics["spec_decode_num_drafts"], 4)
        self.assertEqual(metrics["spec_decode_draft_tokens"], 64)
        self.assertEqual(metrics["spec_decode_accepted_tokens"], 10)
        self.assertEqual(metrics["avg_accept_length"], 3.5)
        self.assertEqual(metrics["spec_verify_ct"], 4)

    def test_aggregate_uses_wall_time_for_throughput(self) -> None:
        results = [
            benchmark.BenchmarkRequestResult("p0", "a", 1.0, "x", output_tokens=10, total_tokens=15),
            benchmark.BenchmarkRequestResult("p1", "b", 2.0, "y", output_tokens=20, total_tokens=30),
        ]

        metrics = benchmark._aggregate_http_results(
            results,
            wall_time_s=3.0,
            backend="sglang",
            dataset="gsm8k",
            num_prompts=2,
            concurrency=2,
        )

        self.assertEqual(metrics["output_tps"], 10.0)
        self.assertEqual(metrics["total_tps"], 15.0)
        self.assertEqual(metrics["latency_mean"], 1.5)

    def test_run_benchmark_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_dir = tmp_path / "out"
            args = SimpleNamespace(
                backend="sglang",
                base_url="http://127.0.0.1:30000",
                model="fake-model",
                dataset="custom",
                num_prompts=2,
                concurrency=1,
                max_new_tokens=8,
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                timeout_s=30.0,
                enable_thinking=False,
                output_dir=str(output_dir),
                cache_dir=None,
                seed=42,
            )

            samples = [
                BenchmarkSample("warmup", "warmup", [{"role": "user", "content": "warmup"}]),
                BenchmarkSample("p0", "hello", [{"role": "user", "content": "hello"}]),
                BenchmarkSample("p1", "bye", [{"role": "user", "content": "bye"}]),
            ]

            with mock.patch.object(benchmark, "_load_tokenizer", return_value=None), mock.patch.object(
                benchmark,
                "_send_sglang",
                return_value={"text": "ok", "meta_info": {"completion_tokens": 4}},
            ) as send_mock, mock.patch.object(
                benchmark,
                "load_benchmark",
                return_value=samples,
            ):
                payload = benchmark.run_benchmark(args)

            self.assertEqual(payload["metrics"]["num_prompts"], 2)
            self.assertEqual(payload["metrics"]["output_tokens"], 8)
            self.assertEqual(send_mock.call_count, 3)
            self.assertTrue((output_dir / "config.json").exists())
            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue((output_dir / "results.jsonl").exists())

    def test_run_vllm_benchmark_uses_messages(self) -> None:
        args = SimpleNamespace(
            backend="vllm",
            base_url="http://127.0.0.1:8000",
            model="fake-model",
            dataset="custom",
            num_prompts=1,
            concurrency=1,
            max_new_tokens=8,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
            timeout_s=30.0,
            enable_thinking=True,
            output_dir=None,
            cache_dir=None,
            seed=42,
        )
        samples = [
            BenchmarkSample("warmup", "warmup", [{"role": "user", "content": "warmup"}]),
            BenchmarkSample("p0", "hello", [{"role": "user", "content": "hello"}]),
        ]

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            benchmark,
            "load_benchmark",
            return_value=samples,
        ), mock.patch.object(
            benchmark,
            "_default_output_dir",
            return_value=Path(tmpdir) / "out",
        ), mock.patch.object(
            benchmark,
            "_send_http",
            return_value={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"completion_tokens": 4, "total_tokens": 6},
            },
        ) as send_mock, mock.patch.object(
            benchmark,
            "_fetch_vllm_spec_metrics",
            side_effect=[
                {"num_drafts": 10.0, "draft_tokens": 160.0, "accepted_tokens": 12.0},
                {"num_drafts": 12.0, "draft_tokens": 192.0, "accepted_tokens": 15.0},
            ],
        ):
            payload = benchmark.run_http_benchmark(args)

        self.assertEqual(payload["metrics"]["backend"], "vllm")
        self.assertEqual(payload["metrics"]["output_tokens"], 4)
        self.assertEqual(payload["metrics"]["avg_accept_length"], 2.5)
        self.assertEqual(send_mock.call_args_list[1].args[1], [{"role": "user", "content": "hello"}])

    def test_build_transformers_baseline_config(self) -> None:
        args = SimpleNamespace(
            model="Qwen/Qwen3-8B",
            spec_algo=None,
            spec_model=None,
            model_hub=None,
            output_dir=None,
            backend="transformers",
            dataset="gsm8k",
            num_prompts=4,
            cache_dir=None,
            max_new_tokens=32,
            temperature=0.0,
            top_p=1.0,
            seed=123,
            device="cpu",
            dtype="float32",
            attention_backend="sdpa",
            enable_thinking=False,
            draft_tokens=16,
        )

        with mock.patch.object(benchmark, "resolve_model_path", side_effect=lambda value, model_hub=None: value):
            config = benchmark._build_transformers_eval_config(args)

        self.assertEqual(config.backend.type, "transformers")
        self.assertEqual(config.backend.target_model, "Qwen/Qwen3-8B")
        self.assertIsNone(config.backend.draft_model)
        self.assertEqual(config.benchmark.max_samples, 4)
        self.assertEqual(config.method.name, "baseline")

    def test_build_transformers_dflash_config(self) -> None:
        args = SimpleNamespace(
            model="Qwen/Qwen3-8B",
            spec_algo="dflash",
            spec_model="z-lab/Qwen3-8B-DFlash-b16",
            model_hub=None,
            output_dir="outputs/test",
            backend="transformers",
            dataset="gsm8k",
            num_prompts=4,
            cache_dir="/tmp/cache",
            max_new_tokens=32,
            temperature=0.0,
            top_p=1.0,
            seed=123,
            device="cpu",
            dtype="float32",
            attention_backend="sdpa",
            enable_thinking=False,
            draft_tokens=16,
        )

        with mock.patch.object(benchmark, "resolve_model_path", side_effect=lambda value, model_hub=None: value):
            config = benchmark._build_transformers_eval_config(args)

        self.assertEqual(config.backend.draft_model, "z-lab/Qwen3-8B-DFlash-b16")
        self.assertEqual(config.method.name, "dflash")
        self.assertEqual(config.method.config["block_size"], 16)
        self.assertEqual(config.benchmark.cache_dir, "/tmp/cache")

    def test_build_transformers_dflash_base_config(self) -> None:
        args = SimpleNamespace(
            model="Qwen/Qwen3-8B",
            spec_algo="dflash_base",
            spec_model="/models/Qwen3-8B-DFlash-b16",
            model_hub=None,
            output_dir="outputs/test_base",
            backend="transformers",
            dataset="gsm8k",
            num_prompts=4,
            cache_dir=None,
            max_new_tokens=32,
            temperature=0.0,
            top_p=1.0,
            seed=123,
            device="cpu",
            dtype="float32",
            attention_backend="sdpa",
            enable_thinking=False,
            draft_tokens=16,
        )

        with mock.patch.object(
            benchmark,
            "resolve_model_path",
            side_effect=lambda value, model_hub=None: value,
        ):
            config = benchmark._build_transformers_eval_config(args)

        self.assertEqual(config.method.name, "dflash_base")
        self.assertEqual(config.backend.draft_model, "/models/Qwen3-8B-DFlash-b16")
        self.assertEqual(config.method.config["block_size"], 16)


if __name__ == "__main__":
    unittest.main()
