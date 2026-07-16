"""Verified Qwen3-8B DFlash base contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DFLASH_BASE_VARIANT = "dflash_base"
DFLASH_BASE_NUM_DRAFT_LAYERS = 5
DFLASH_BASE_MASK_TOKEN_ID = 151669
DFLASH_BASE_BLOCK_SIZE = 16
DFLASH_BASE_TARGET_LAYER_IDS = (1, 9, 17, 25, 33)


@dataclass(frozen=True, slots=True)
class DFlashBaseContract:
    num_draft_layers: int = DFLASH_BASE_NUM_DRAFT_LAYERS
    mask_token_id: int = DFLASH_BASE_MASK_TOKEN_ID
    block_size: int = DFLASH_BASE_BLOCK_SIZE
    target_layer_ids: tuple[int, ...] = DFLASH_BASE_TARGET_LAYER_IDS

    def validate_model_config(self, config: Any) -> None:
        errors: list[str] = []
        if int(config.num_hidden_layers) != self.num_draft_layers:
            errors.append(
                f"num_hidden_layers={config.num_hidden_layers}, expected {self.num_draft_layers}"
            )
        dflash_config = getattr(config, "dflash_config", {}) or {}
        if int(dflash_config.get("mask_token_id", -1)) != self.mask_token_id:
            errors.append(
                f"mask_token_id={dflash_config.get('mask_token_id')}, "
                f"expected {self.mask_token_id}"
            )
        if int(dflash_config.get("block_size", getattr(config, "block_size", -1))) != self.block_size:
            errors.append(
                f"block_size={dflash_config.get('block_size', getattr(config, 'block_size', None))}, "
                f"expected {self.block_size}"
            )
        layer_ids = tuple(int(value) for value in dflash_config.get("target_layer_ids", ()))
        if layer_ids != self.target_layer_ids:
            errors.append(f"target_layer_ids={list(layer_ids)}, expected {list(self.target_layer_ids)}")
        variant = dflash_config.get("variant")
        if variant not in {None, DFLASH_BASE_VARIANT}:
            errors.append(f"variant={variant!r}, expected {DFLASH_BASE_VARIANT!r}")
        if errors:
            raise ValueError("Invalid dflash_base checkpoint: " + "; ".join(errors))


DFLASH_BASE_CONTRACT = DFlashBaseContract()


def apply_dflash_base_config(config: Any) -> Any:
    """Mutate a copied target config into the verified base draft contract."""

    config.num_hidden_layers = DFLASH_BASE_NUM_DRAFT_LAYERS
    config.num_target_layers = getattr(config, "num_target_layers", None) or 36
    config.layer_types = ["full_attention"] * DFLASH_BASE_NUM_DRAFT_LAYERS
    config.dflash_config = {
        "variant": DFLASH_BASE_VARIANT,
        "target_layer_ids": list(DFLASH_BASE_TARGET_LAYER_IDS),
        "block_size": DFLASH_BASE_BLOCK_SIZE,
        "mask_token_id": DFLASH_BASE_MASK_TOKEN_ID,
    }
    return config


__all__ = [
    "DFLASH_BASE_BLOCK_SIZE",
    "DFLASH_BASE_CONTRACT",
    "DFLASH_BASE_MASK_TOKEN_ID",
    "DFLASH_BASE_NUM_DRAFT_LAYERS",
    "DFLASH_BASE_TARGET_LAYER_IDS",
    "DFLASH_BASE_VARIANT",
    "DFlashBaseContract",
    "apply_dflash_base_config",
]
