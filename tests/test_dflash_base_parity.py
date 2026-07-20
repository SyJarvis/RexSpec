"""GPU parity gate for the local official DFlash checkpoint.

Run explicitly with:
REXSPEC_RUN_DFLASH_BASE_PARITY=1 PYTHONPATH=src \
  python -m pytest tests/test_dflash_base_parity.py -q
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from rexspec.reference.dflash_base.qwen3 import (
    DFlashBaseDraftModel,
    dflash_base_generate,
)


TARGET_PATH = Path("/home/runke.zhong/research/models/Qwen3-8B")
DRAFT_PATH = Path("/home/runke.zhong/research/models/Qwen3-8B-DFlash-b16")
OFFICIAL_SOURCE = Path(
    "/home/runke.zhong/research/projects/dflash/acceleration/dflash/dflash/model.py"
)


@unittest.skipUnless(
    os.environ.get("REXSPEC_RUN_DFLASH_BASE_PARITY") == "1",
    "Set REXSPEC_RUN_DFLASH_BASE_PARITY=1 to run the GPU parity gate.",
)
class DFlashBaseGpuParityTest(unittest.TestCase):
    def test_official_and_base_generation_match(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required.")
        for path in (TARGET_PATH, DRAFT_PATH, OFFICIAL_SOURCE):
            if not path.exists():
                self.skipTest(f"Missing local parity artifact: {path}")

        tokenizer = AutoTokenizer.from_pretrained(TARGET_PATH)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "How many divisors does 196 have?"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = tokenizer([prompt], return_tensors="pt").input_ids.cuda()
        target = (
            AutoModelForCausalLM.from_pretrained(
                TARGET_PATH,
                dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
        )
        target_only_ids = target.generate(
            input_ids,
            max_new_tokens=32,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        ).cpu()
        official_draft = (
            AutoModel.from_pretrained(
                DRAFT_PATH,
                trust_remote_code=True,
                dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
        )
        official_module = _load_official_module()
        official = official_module.dflash_generate(
            official_draft,
            target=target,
            input_ids=input_ids,
            max_new_tokens=32,
            stop_token_ids=[tokenizer.eos_token_id],
            temperature=0.0,
            return_stats=True,
        )
        official_ids = official.output_ids.cpu()
        official_advance = list(official.acceptance_lengths)

        del official_draft
        torch.cuda.empty_cache()
        base_draft = (
            DFlashBaseDraftModel.from_pretrained(
                DRAFT_PATH,
                dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
        )
        base = dflash_base_generate(
            base_draft,
            target=target,
            input_ids=input_ids,
            max_new_tokens=32,
            stop_token_ids=[tokenizer.eos_token_id],
            temperature=0.0,
        )

        self.assertTrue(torch.equal(base.output_ids, official_ids))
        self.assertEqual(base.stats.advance_lengths, official_advance)
        self.assertTrue(torch.equal(base.output_ids, target_only_ids))


def _load_official_module():
    spec = importlib.util.spec_from_file_location(
        "_rexspec_official_dflash_base",
        OFFICIAL_SOURCE,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import official DFlash source: {OFFICIAL_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    unittest.main()
