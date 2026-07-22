"""Configuration objects for DFlash draft models.

The DFlash implementation is split by target architecture, but these settings
describe the algorithm itself and should remain architecture-neutral.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


DFLASH_VARIANT = "dflash"
DFLASH_NUM_DRAFT_LAYERS = 5
DFLASH_MASK_TOKEN_ID = 151669
DFLASH_BLOCK_SIZE = 16
DFLASH_TARGET_LAYER_IDS = (1, 9, 17, 25, 33)
_COMPATIBLE_VARIANTS = {None, DFLASH_VARIANT, "dflash_base"}
_COMPATIBLE_ARCHITECTURES = {
    "DFlashDraftModel",
    "DFlashBaseDraftModel",
}


TargetArchitecture = Literal["qwen3", "deepseekv4"]


@dataclass(frozen=True, slots=True)
class DFlashContract:
    """Canonical dense Qwen3 DFlash checkpoint contract.

    ``dflash_base`` metadata is accepted only as a compatibility spelling for
    checkpoints that already implement this exact five-layer contract.
    """

    num_draft_layers: int = DFLASH_NUM_DRAFT_LAYERS
    mask_token_id: int = DFLASH_MASK_TOKEN_ID
    block_size: int = DFLASH_BLOCK_SIZE
    target_layer_ids: tuple[int, ...] = DFLASH_TARGET_LAYER_IDS

    def validate_model_config(self, config: Any) -> None:
        errors: list[str] = []
        dflash_config = getattr(config, "dflash_config", {}) or {}
        if int(getattr(config, "num_hidden_layers", -1)) != self.num_draft_layers:
            errors.append(
                f"num_hidden_layers={getattr(config, 'num_hidden_layers', None)}, "
                f"expected {self.num_draft_layers}"
            )
        if int(dflash_config.get("mask_token_id", -1)) != self.mask_token_id:
            errors.append(
                f"mask_token_id={dflash_config.get('mask_token_id')}, "
                f"expected {self.mask_token_id}"
            )
        checkpoint_block_size = dflash_config.get(
            "block_size", getattr(config, "block_size", -1)
        )
        if int(checkpoint_block_size) != self.block_size:
            errors.append(
                f"block_size={checkpoint_block_size}, expected {self.block_size}"
            )
        layer_ids = tuple(
            int(value) for value in dflash_config.get("target_layer_ids", ())
        )
        if layer_ids != self.target_layer_ids:
            errors.append(
                f"target_layer_ids={list(layer_ids)}, "
                f"expected {list(self.target_layer_ids)}"
            )
        variant = dflash_config.get("variant")
        if variant not in _COMPATIBLE_VARIANTS:
            errors.append(
                f"variant={variant!r}, expected {DFLASH_VARIANT!r} "
                "(or legacy metadata 'dflash_base')"
            )
        architectures = set(getattr(config, "architectures", None) or ())
        if architectures and architectures.isdisjoint(_COMPATIBLE_ARCHITECTURES):
            errors.append(
                f"architectures={sorted(architectures)!r}, expected DFlashDraftModel"
            )
        if errors:
            raise ValueError(
                "Checkpoint does not implement the canonical DFlash contract: "
                + "; ".join(errors)
            )


DFLASH_CONTRACT = DFlashContract()


def validate_dflash_model_config(config: Any) -> None:
    """Validate dense checkpoints strictly and model-specific checkpoints structurally."""

    dflash_config = getattr(config, "dflash_config", {}) or {}
    target_layer_ids = tuple(
        int(value) for value in dflash_config.get("target_layer_ids", ())
    )
    is_dense_qwen3 = (
        int(getattr(config, "num_target_layers", -1)) == 36
        or int(dflash_config.get("mask_token_id", -1)) == DFLASH_MASK_TOKEN_ID
        or target_layer_ids == DFLASH_TARGET_LAYER_IDS
        or dflash_config.get("variant") == "dflash_base"
    )
    if is_dense_qwen3:
        DFLASH_CONTRACT.validate_model_config(config)
        return

    errors: list[str] = []
    if int(getattr(config, "num_hidden_layers", 0)) < 1:
        errors.append("num_hidden_layers must be positive")
    if not target_layer_ids:
        errors.append("dflash_config.target_layer_ids must be non-empty")
    if dflash_config.get("mask_token_id") is None:
        errors.append("dflash_config.mask_token_id is required")
    block_size = dflash_config.get("block_size", getattr(config, "block_size", None))
    if block_size is None or int(block_size) < 2:
        errors.append("block_size must be >= 2")
    architectures = set(getattr(config, "architectures", None) or ())
    if architectures and "DFlashDraftModel" not in architectures:
        errors.append("architectures must contain DFlashDraftModel")
    if errors:
        raise ValueError(
            "Invalid model-specific DFlash checkpoint: " + "; ".join(errors)
        )


def apply_dflash_config(config: Any) -> Any:
    """Mutate a copied Qwen3 target config into a canonical draft config."""

    config.num_hidden_layers = DFLASH_NUM_DRAFT_LAYERS
    config.num_target_layers = getattr(config, "num_target_layers", None) or 36
    config.layer_types = ["full_attention"] * DFLASH_NUM_DRAFT_LAYERS
    config.architectures = ["DFlashDraftModel"]
    config.dflash_config = {
        "variant": DFLASH_VARIANT,
        "target_layer_ids": list(DFLASH_TARGET_LAYER_IDS),
        "block_size": DFLASH_BLOCK_SIZE,
        "mask_token_id": DFLASH_MASK_TOKEN_ID,
    }
    return config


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
