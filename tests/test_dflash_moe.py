from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from rexspec.models.dflash.config import validate_dflash_model_config
from rexspec.models.dflash.qwen3_moe.model import (
    Qwen35MoeTargetVerifier,
    dflash_generate_qwen35_moe,
)


class _FakeEmbedding:
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*input_ids.shape, 4)


class _FakeMoeTarget:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(embed_tokens=_FakeEmbedding())
        self.forward_inputs: list[list[int]] = []

    def __call__(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        self.forward_inputs.append(input_ids[0].tolist())
        logits = torch.zeros(*input_ids.shape, 16)
        for index, token_id in enumerate(input_ids[0].tolist()):
            logits[0, index, (token_id + 1) % 16] = 10
        hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        return SimpleNamespace(
            logits=logits,
            hidden_states=[hidden, hidden],
            past_key_values=kwargs.get("past_key_values"),
        )

    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(*hidden_states.shape[:-1], 16)
        for index in range(hidden_states.shape[1]):
            logits[:, index, 4 + index] = 10
        return logits


class _FakeDraft:
    block_size = 4
    mask_token_id = 15
    target_layer_ids = [0]
    config = SimpleNamespace(dflash_config={"mask_token_id": 15})

    def __init__(self) -> None:
        self.context_lengths: list[int] = []

    def __call__(
        self,
        *,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        self.context_lengths.append(target_hidden.shape[1])
        return torch.zeros_like(noise_embedding)


def test_model_specific_checkpoint_uses_its_own_contract() -> None:
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
    )
    config.num_target_layers = 40
    config.block_size = 8
    config.architectures = ["DFlashDraftModel"]
    config.dflash_config = {
        "target_layer_ids": [1, 10, 19, 28, 37],
        "mask_token_id": 248070,
        "block_size": 8,
    }

    validate_dflash_model_config(config)


def test_moe_verifier_commits_only_accepted_path() -> None:
    target = _FakeMoeTarget()
    verifier = Qwen35MoeTargetVerifier(target, target_layer_ids=[0])
    first_token, _ = verifier.prefill(torch.tensor([[1, 2]]))
    output_tokens = [1, 2, first_token]

    result = verifier.verify(
        anchor_token=first_token,
        proposed_tokens=[4, 9],
        output_tokens=output_tokens,
        max_total_tokens=8,
    )

    assert target.forward_inputs == [[1, 2], [3], [4]]
    assert result.accepted_draft_tokens == 1
    assert output_tokens == [1, 2, 3, 4, 5]
    assert verifier.target_forward_count == 3


def test_moe_generation_context_ends_before_anchor_and_accepts() -> None:
    target = _FakeMoeTarget()
    draft = _FakeDraft()

    result = dflash_generate_qwen35_moe(
        target=target,
        draft=draft,
        input_ids=torch.tensor([[1, 2]]),
        max_new_tokens=4,
        block_size=4,
    )

    assert draft.context_lengths[0] == 2
    assert result.stats.accepted_draft_tokens > 0
    assert result.stats.target_forward_count == len(target.forward_inputs)
