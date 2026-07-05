#!/usr/bin/env python
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rexspec.config.schema import BenchmarkConfig
from rexspec.data import adapt_row, get_dataset_spec, list_dataset_specs, load_benchmark, load_url_jsonl


class DatasetLoadingTest(unittest.TestCase):
    def test_loads_local_jsonl_with_custom_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            rows = [
                {"id": "a", "instruction": "Say hi", "expected": "hi"},
                {"id": "b", "instruction": "Say bye", "expected": "bye"},
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            samples = load_benchmark(
                BenchmarkConfig(
                    name="custom",
                    path=str(path),
                    task_type="instruction",
                    prompt_field="instruction",
                    reference_field="expected",
                    max_samples=1,
                )
            )

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].prompt_id, "a")
        self.assertEqual(samples[0].prompt, "Say hi")
        self.assertEqual(samples[0].answer, "hi")
        self.assertEqual(samples[0].task_type, "instruction")

    def test_gsm8k_adapter_extracts_final_answer(self) -> None:
        sample = adapt_row(
            {"question": "What is 2+2?", "answer": "2 + 2 = 4\n#### 4"},
            idx=0,
            dataset_name="gsm8k",
            task_type="math",
        )

        self.assertEqual(
            sample.prompt,
            "What is 2+2?\nPlease reason step by step, and put your final answer within \\boxed{}.",
        )
        self.assertEqual(sample.answer, "4")
        self.assertEqual(sample.reference.solution, "2 + 2 = 4\n#### 4")
        self.assertEqual(sample.task_type, "math")

    def test_builtin_registry_contains_expected_eval_datasets(self) -> None:
        names = {spec.name for spec in list_dataset_specs()}
        self.assertIn("gsm8k", names)
        self.assertIn("math500", names)
        self.assertIn("humaneval", names)
        self.assertEqual(get_dataset_spec("humaneval").task_type, "code")

    def test_shuffle_is_seeded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            rows = [{"id": str(idx), "prompt": f"p{idx}"} for idx in range(5)]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            config = BenchmarkConfig(name="custom", path=str(path), shuffle=True)
            first = [sample.prompt_id for sample in load_benchmark(config, seed=7)]
            second = [sample.prompt_id for sample in load_benchmark(config, seed=7)]

        self.assertEqual(first, second)
        self.assertNotEqual(first, [str(idx) for idx in range(5)])

    def test_url_jsonl_loader_uses_cache_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            source = tmp_path / "source.jsonl"
            cache_dir = tmp_path / "cache"
            source.write_text(json.dumps({"id": "x", "prompt": "hello"}) + "\n", encoding="utf-8")

            rows = load_url_jsonl(source.as_uri(), cache_dir=cache_dir)

            self.assertEqual(rows, [{"id": "x", "prompt": "hello"}])
            self.assertTrue(any(cache_dir.rglob("*.jsonl")))


if __name__ == "__main__":
    unittest.main()
