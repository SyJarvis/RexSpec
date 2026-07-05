"""Shared DFlash contracts and tensor utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs.
    torch = None

    class _MissingTorchModule:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            if self.__class__ is not _MissingTorchModule:
                raise ModuleNotFoundError(
                    "DFlash model classes require torch to be installed."
                )

    class nn:  # type: ignore[no-redef]
        Module = _MissingTorchModule

from .config import DFlashConfig


def _require_torch() -> Any:
    if torch is None:
        raise ModuleNotFoundError("DFlash tensor utilities require torch to be installed.")
    return torch


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Choose approximately even target layers for DFlash conditioning.

    This mirrors the reference DFlash implementation and avoids the first and
    last few target layers by default.
    """

    if num_target_layers < 1:
        raise ValueError("num_target_layers must be >= 1.")
    if num_draft_layers < 1:
        raise ValueError("num_draft_layers must be >= 1.")
    if num_draft_layers == 1:
        return [num_target_layers // 2]

    start = 1
    end = max(start, num_target_layers - 3)
    span = end - start
    return [
        int(round(start + (idx * span) / (num_draft_layers - 1)))
        for idx in range(num_draft_layers)
    ]


def resolve_target_layer_ids(config: DFlashConfig) -> list[int]:
    """Return explicit target layer ids from config or a deterministic default."""

    config.validate()
    if config.target_layer_ids is not None:
        return list(config.target_layer_ids)
    if config.num_target_layers is None:
        raise ValueError("num_target_layers is required when target_layer_ids is not set.")
    return build_target_layer_ids(config.num_target_layers, config.num_draft_layers)


def extract_context_feature(
    hidden_states: Sequence[torch.Tensor],
    layer_ids: Sequence[int],
    *,
    hidden_state_offset: int = 1,
) -> torch.Tensor:
    """Concatenate selected target hidden states along the last dimension.

    Hugging Face causal LM outputs usually include embedding states at index 0,
    so DFlash layer ids are offset by one by default.
    """

    torch_module = _require_torch()
    if not layer_ids:
        raise ValueError("layer_ids cannot be empty.")

    selected_states = []
    for layer_id in layer_ids:
        index = layer_id + hidden_state_offset
        try:
            selected_states.append(hidden_states[index])
        except IndexError as exc:
            raise IndexError(
                f"Target hidden state layer {layer_id} resolves to index {index}, "
                f"but only {len(hidden_states)} hidden state tensors were provided."
            ) from exc

    return torch_module.cat(selected_states, dim=-1)


def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    """Sample token ids from logits, using greedy decoding when temperature is 0."""

    torch_module = _require_torch()
    if temperature < 1e-5:
        return torch_module.argmax(logits, dim=-1)

    batch_size, seq_len, vocab_size = logits.shape
    probs = torch_module.softmax(logits.reshape(-1, vocab_size) / temperature, dim=-1)
    return torch_module.multinomial(probs, num_samples=1).reshape(batch_size, seq_len)


sample_tokens = sample


def build_masked_block(
    anchor_ids: torch.Tensor,
    *,
    block_size: int,
    mask_token_id: int,
) -> torch.Tensor:
    """Build `[anchor, mask, mask, ...]` block ids for DFlash proposal."""

    if anchor_ids.ndim != 1:
        raise ValueError("anchor_ids must be a 1D tensor with shape [batch].")
    if block_size < 1:
        raise ValueError("block_size must be >= 1.")

    torch_module = _require_torch()
    block = torch_module.full(
        (anchor_ids.shape[0], block_size),
        fill_value=mask_token_id,
        dtype=anchor_ids.dtype,
        device=anchor_ids.device,
    )
    block[:, 0] = anchor_ids
    return block


@dataclass(slots=True)
class DFlashDraftInputs:
    """Inputs needed by an architecture-specific DFlash forward pass."""

    noise_embedding: torch.Tensor
    target_hidden_states: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor | None = None
    past_key_values: Any | None = None
    use_cache: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DFlashDraftOutput:
    """Architecture-neutral DFlash forward output."""

    hidden_states: torch.Tensor
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    aux: dict[str, Any] = field(default_factory=dict)


class DFlashDraftModelBase(nn.Module, ABC):
    """Base class for architecture-specific DFlash draft models."""

    algorithm = "dflash"

    def __init__(self, dflash_config: DFlashConfig) -> None:
        super().__init__()
        dflash_config.validate()
        self.dflash_config = dflash_config
        self.block_size = dflash_config.block_size
        self.mask_token_id = dflash_config.mask_token_id
        self.target_layer_ids = resolve_target_layer_ids(dflash_config)

    @abstractmethod
    def forward_dflash(self, inputs: DFlashDraftInputs) -> DFlashDraftOutput:
        """Run the architecture-specific DFlash forward pass."""

    def score_training_batch(self, batch: Any, **kwargs: Any) -> DFlashDraftOutput:
        """Training adapter hook used by RexSpec trainers."""

        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement score_training_batch yet."
        )
