from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from rexspec.models.smflash import (
    FastFlashDraftModel,
    dflash_block_kl,
    dflash_generate,
    make_compressed_dflash_config,
)


def test_smflash_trains_with_canonical_block_kl() -> None:
    target_config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
    )
    config = make_compressed_dflash_config(
        target_config,
        draft_hidden_size=8,
        draft_num_layers=2,
        draft_num_attention_heads=2,
        draft_num_key_value_heads=1,
        draft_intermediate_size=16,
        block_size=4,
        target_layer_ids=[0, 2],
        mask_token_id=31,
    )
    draft = FastFlashDraftModel(config)
    embedding = torch.nn.Embedding(32, 16)
    lm_head = torch.nn.Linear(16, 32, bias=False)
    args = SimpleNamespace(
        block_size=4,
        mask_token_id=31,
        rollout_steps=3,
        dflash_decay_gamma=4.0,
    )

    loss = dflash_block_kl(
        id_tensor=torch.tensor([1, 2, 3, 4, 5, 6]),
        target_hidden=torch.randn(6, 32),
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

    assert torch.isfinite(loss)
    assert draft.noise_compressor.value_proj.weight.grad is not None


class _FakeEmbedding:
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*input_ids.shape, 4)


class _FakeTarget:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(embed_tokens=_FakeEmbedding())
        self.calls = 0

    def __call__(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        self.calls += 1
        logits = torch.zeros(*input_ids.shape, 64)
        if self.calls == 1:
            logits[:, -1, 10] = 10
        else:
            logits[:, 0, 20] = 10
            logits[:, 1, 31] = 10
        hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        return SimpleNamespace(
            logits=logits,
            hidden_states=[hidden, hidden],
            past_key_values=kwargs.get("past_key_values"),
        )


class _FakeFastFlash:
    block_size = 3
    mask_token_id = 63
    target_layer_ids = [0]

    def precompute_context_kv(self, **_kwargs) -> None:
        return None

    def refine_block(
        self,
        *,
        block_output_ids: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_output_ids[:, 1:] = torch.tensor([[20, 30]])
        return block_output_ids, torch.ones(1, 2)


def test_smflash_generation_uses_one_target_verify_per_round() -> None:
    target = _FakeTarget()

    result = dflash_generate(
        model=_FakeFastFlash(),
        target=target,
        input_ids=torch.tensor([[7]]),
        max_new_tokens=3,
        stop_token_ids=[31],
        temperature=0.0,
        return_stats=True,
    )

    assert result.output_ids.tolist() == [[7, 10, 20, 31]]
    assert result.acceptance_lengths == [1]
    assert result.avg_acceptance_length == 2.0
    assert result.target_forward_count == 2
