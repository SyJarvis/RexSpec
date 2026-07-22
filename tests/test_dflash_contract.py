from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import AutoConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from rexspec.models.dflash import DFLASH_CONTRACT
from rexspec.models.dflash.qwen3 import (
    DFlashDraftModel,
    dflash_block_kl,
    dflash_generate,
)
from rexspec.speculative.dflash.runner import DFlashRunner
from rexspec.speculative.registry import create_runner
from rexspec.train.dflash import TrainDFlashArgs, _build_draft_config


OFFICIAL_CHECKPOINT = Path("/home/runke.zhong/research/models/Qwen3-8B-DFlash-b16")


class FakeCache:
    instances: list["FakeCache"] = []

    def __init__(self) -> None:
        self.length = 0
        self.crop_calls: list[int] = []
        self.__class__.instances.append(self)

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, length: int) -> None:
        self.crop_calls.append(length)
        self.length = min(self.length, length)


class FakeEmbedding:
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*input_ids.shape, 4)


class FakeTarget:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(embed_tokens=FakeEmbedding())
        self.calls: list[list[int]] = []

    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(*hidden_states.shape[:-1], 64)
        logits[0, 0, 20] = 1.0
        logits[0, 1, 30] = 1.0
        return logits

    def __call__(self, input_ids: torch.Tensor, **_kwargs) -> SimpleNamespace:
        self.calls.append(input_ids[0].tolist())
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 64)
        if len(self.calls) == 1:
            logits[0, 0, 10] = 2.0
        else:
            logits[0, :, 0] = 1.0
            logits[0, 0, 20] = 2.0
            logits[0, 1, 31] = 2.0
        hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        return SimpleNamespace(
            logits=logits,
            hidden_states=[hidden, hidden],
            past_key_values=_kwargs.get("past_key_values"),
        )


class FakeDraft:
    block_size = 3
    mask_token_id = 99
    target_layer_ids = [0]

    def __call__(self, noise_embedding: torch.Tensor, **_kwargs) -> torch.Tensor:
        return torch.zeros_like(noise_embedding)


class RecordingDraft:
    def __init__(self) -> None:
        self.target_hidden_shape: tuple[int, ...] | None = None
        self.position_ids: torch.Tensor | None = None

    def __call__(
        self,
        *,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        position_ids: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        self.target_hidden_shape = tuple(target_hidden.shape)
        self.position_ids = position_ids
        return noise_embedding


class DFlashContractTest(unittest.TestCase):
    def test_registry_resolves_canonical_runner(self) -> None:
        self.assertIsInstance(create_runner("dflash"), DFlashRunner)

    def test_official_checkpoint_config_matches_contract(self) -> None:
        if not OFFICIAL_CHECKPOINT.exists():
            self.skipTest("Local official checkpoint is unavailable.")
        config = AutoConfig.from_pretrained(OFFICIAL_CHECKPOINT)
        DFLASH_CONTRACT.validate_model_config(config)

    def test_training_config_has_canonical_metadata(self) -> None:
        target_config = Qwen3Config(num_hidden_layers=36)
        args = TrainDFlashArgs(
            cache_dir="unused",
            num_draft_layers=5,
            mask_token_id=151669,
            block_size=16,
        )
        config = _build_draft_config(
            target_config,
            args,
            [1, 9, 17, 25, 33],
        )

        DFLASH_CONTRACT.validate_model_config(config)
        self.assertEqual(config.architectures, ["DFlashDraftModel"])
        self.assertEqual(config.dflash_config["variant"], "dflash")

    def test_legacy_base_metadata_loads_same_contract(self) -> None:
        config = Qwen3Config(num_hidden_layers=5)
        config.num_target_layers = 36
        config.layer_types = ["full_attention"] * 5
        config.architectures = ["DFlashBaseDraftModel"]
        config.dflash_config = {
            "variant": "dflash_base",
            "target_layer_ids": [1, 9, 17, 25, 33],
            "block_size": 16,
            "mask_token_id": 151669,
        }

        DFLASH_CONTRACT.validate_model_config(config)

    def test_old_six_layer_contract_is_rejected(self) -> None:
        config = Qwen3Config(num_hidden_layers=6)
        config.num_target_layers = 36
        config.architectures = ["Qwen3DFlashDraftModel"]
        config.dflash_config = {
            "variant": "dflash",
            "target_layer_ids": [1, 7, 14, 20, 27, 33],
            "block_size": 16,
            "mask_token_id": 151643,
        }

        with self.assertRaisesRegex(ValueError, "canonical DFlash contract"):
            DFLASH_CONTRACT.validate_model_config(config)

    def test_generation_uses_one_full_block_verify(self) -> None:
        FakeCache.instances.clear()
        target = FakeTarget()
        with mock.patch(
            "rexspec.models.dflash.qwen3.generation.DynamicCache",
            FakeCache,
        ):
            result = dflash_generate(
                draft=FakeDraft(),
                target=target,
                input_ids=torch.tensor([[7]]),
                max_new_tokens=4,
                stop_token_ids=[31],
            )

        self.assertEqual(target.calls, [[7], [10, 20, 30]])
        self.assertEqual(result.output_ids.tolist(), [[7, 10, 20, 31]])
        self.assertEqual(result.stats.acceptance_lengths, [1])
        self.assertEqual(result.stats.advance_lengths, [2])
        self.assertEqual(result.stats.target_forward_count, 2)
        self.assertEqual(FakeCache.instances[0].crop_calls, [3])
        self.assertEqual(FakeCache.instances[1].crop_calls, [1, 3])

    def test_training_context_stops_before_anchor(self) -> None:
        draft = RecordingDraft()
        args = SimpleNamespace(
            block_size=4,
            mask_token_id=151669,
            rollout_steps=3,
            dflash_decay_gamma=4.0,
        )
        id_tensor = torch.tensor([1, 2, 3, 4, 5, 6])
        target_hidden = torch.randn(6, 8)
        verifier_hidden = torch.randn(6, 4)
        embedding = lambda token_ids: torch.zeros(*token_ids.shape, 4)

        loss = dflash_block_kl(
            id_tensor=id_tensor,
            target_hidden=target_hidden,
            verifier_last_hidden=verifier_hidden,
            anchor=2,
            draft=draft,
            embed=embedding,
            lm_head=lambda hidden: torch.nn.functional.pad(hidden, (0, 4)),
            args=args,
            device=torch.device("cpu"),
            torch_module=torch,
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(draft.target_hidden_shape, (1, 2, 8))
        self.assertEqual(draft.position_ids.tolist(), [[0, 1, 2, 3, 4, 5]])

    def test_dense_training_step_smoke(self) -> None:
        config = Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
        )
        config.num_target_layers = 36
        config.layer_types = ["full_attention"] * 5
        config.architectures = ["DFlashDraftModel"]
        config.dflash_config = {
            "variant": "dflash",
            "target_layer_ids": [1, 9, 17, 25, 33],
            "block_size": 16,
            "mask_token_id": 151669,
        }
        draft = DFlashDraftModel(config)
        lm_head = torch.nn.Linear(16, 32, bias=False)
        args = SimpleNamespace(
            block_size=16,
            mask_token_id=151669,
            rollout_steps=3,
            dflash_decay_gamma=4.0,
        )
        embedding = lambda token_ids: torch.zeros(*token_ids.shape, 16)

        loss = dflash_block_kl(
            id_tensor=torch.tensor([1, 2, 3, 4, 5, 6]),
            target_hidden=torch.randn(6, 80),
            verifier_last_hidden=torch.randn(6, 16),
            anchor=2,
            draft=draft,
            embed=embedding,
            lm_head=lm_head,
            args=args,
            device=torch.device("cpu"),
            torch_module=torch,
        )
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(draft.fc.weight.grad)


if __name__ == "__main__":
    unittest.main()
