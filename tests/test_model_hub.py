#!/usr/bin/env python
from __future__ import annotations

import os
import tempfile
import unittest

from rexspec import model_hub


class ModelHubTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
