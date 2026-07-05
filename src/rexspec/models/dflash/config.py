"""Configuration objects for DFlash draft models.

The DFlash implementation is split by target architecture, but these settings
describe the algorithm itself and should remain architecture-neutral.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


TargetArchitecture = Literal["qwen3", "deepseekv4"]


@dataclass(slots=True)
class DFlashConfig:
    """Architecture-neutral DFlash configuration.

    `block_size` includes the anchor token position. A block size of 16 means
    the drafter proposes up to 15 speculative tokens after the current anchor.
    """

    target_architecture: TargetArchitecture
    block_size: int
    num_draft_layers: int
    num_target_layers: int | None = None
    target_layer_ids: list[int] | None = None
    mask_token_id: int | None = None
    hidden_size: int | None = None
    draft_vocab_size: int | None = None
    max_anchors: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def speculative_tokens(self) -> int:
        return max(self.block_size - 1, 0)

    def validate(self) -> None:
        if self.block_size < 1:
            raise ValueError("DFlash block_size must be >= 1.")
        if self.num_draft_layers < 1:
            raise ValueError("DFlash num_draft_layers must be >= 1.")
        if self.target_layer_ids is not None and not self.target_layer_ids:
            raise ValueError("target_layer_ids cannot be an empty list.")
        if self.num_target_layers is not None and self.num_target_layers < 1:
            raise ValueError("num_target_layers must be >= 1 when provided.")
        if self.max_anchors is not None and self.max_anchors < 1:
            raise ValueError("max_anchors must be >= 1 when provided.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "target_architecture": self.target_architecture,
            "block_size": self.block_size,
            "num_draft_layers": self.num_draft_layers,
            "num_target_layers": self.num_target_layers,
            "target_layer_ids": self.target_layer_ids,
            "mask_token_id": self.mask_token_id,
            "hidden_size": self.hidden_size,
            "draft_vocab_size": self.draft_vocab_size,
            "max_anchors": self.max_anchors,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DFlashConfig":
        known = {
            "target_architecture",
            "block_size",
            "num_draft_layers",
            "num_target_layers",
            "target_layer_ids",
            "mask_token_id",
            "hidden_size",
            "draft_vocab_size",
            "max_anchors",
            "extra",
        }
        kwargs = {key: values[key] for key in known if key in values}
        extras = {key: value for key, value in values.items() if key not in known}
        kwargs["extra"] = {**kwargs.get("extra", {}), **extras}
        config = cls(**kwargs)
        config.validate()
        return config


@dataclass(slots=True)
class DFlashTrainingConfig:
    """Training-only DFlash options."""

    learning_rate: float = 3e-4
    loss_reduction: Literal["mean", "sum", "none"] = "mean"
    position_loss_weights: list[float] | None = None
    distillation_weight: float = 0.0
    ce_weight: float = 1.0

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.distillation_weight < 0 or self.ce_weight < 0:
            raise ValueError("loss weights must be non-negative.")
