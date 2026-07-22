#!/usr/bin/env python
from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch


from rexspec.models.dflash.qwen3.generation import dflash_generate


class FakeCache:
    def crop(self, _length: int) -> None:
        return None


class FakeEmbedding:
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*input_ids.shape, 4)


class FakeTarget:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(embed_tokens=FakeEmbedding())
        self._verify_calls = 0

    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(hidden_states.shape[0], hidden_states.shape[1], 64)
        logits[0, 0, 20] = 1.0
        logits[0, 1, 30] = 1.0
        return logits

    def __call__(self, input_ids: torch.Tensor, **_kwargs) -> SimpleNamespace:
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 64)
        if input_ids.shape[1] == 1:
            logits[0, 0, 10] = 1.0
        else:
            self._verify_calls += 1
            logits[0, :, 0] = 1.0
            logits[0, 0, 20] = 2.0
            if input_ids.shape[1] > 1:
                logits[0, 1, 31] = 2.0
        hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        return SimpleNamespace(logits=logits, hidden_states=[hidden, hidden], past_key_values=FakeCache())


class FakeDraft:
    block_size = 3
    mask_token_id = 99
    target_layer_ids = [0]
    config = SimpleNamespace(dflash_config={"mask_token_id": 99})

    def __call__(self, noise_embedding: torch.Tensor, **_kwargs) -> torch.Tensor:
        return torch.zeros_like(noise_embedding)


class DFlashGenerationTest(unittest.TestCase):
    def test_returns_output_and_acceptance_stats(self) -> None:
        result = dflash_generate(
            draft=FakeDraft(),
            target=FakeTarget(),
            input_ids=torch.tensor([[7]]),
            max_new_tokens=4,
            stop_token_ids=[31],
        )

        self.assertEqual(result.output_ids.tolist(), [[7, 10, 20, 31]])
        self.assertEqual(result.num_input_tokens, 1)
        self.assertEqual(result.num_output_tokens, 3)
        self.assertEqual(result.stats.acceptance_lengths, [1])
        self.assertEqual(result.stats.advance_lengths, [2])
        self.assertEqual(result.stats.accepted_draft_tokens, 1)
        self.assertEqual(result.stats.proposed_draft_tokens, 2)
        self.assertEqual(result.stats.acceptance_rate, 0.5)
        self.assertEqual(result.stats.avg_acceptance_length, 2.0)
        self.assertEqual(result.stats.avg_advance_length, 2.0)
        self.assertEqual(result.stats.target_forward_count, 2)


if __name__ == "__main__":
    unittest.main()
