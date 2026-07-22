"""DFlash draft model package."""

from .base import (
    DFlashDraftInputs,
    DFlashDraftModelBase,
    DFlashDraftOutput,
    build_masked_block,
    build_target_layer_ids,
    extract_context_feature,
    resolve_target_layer_ids,
    sample_tokens,
)
from .config import (
    DFLASH_BLOCK_SIZE,
    DFLASH_CONTRACT,
    DFLASH_MASK_TOKEN_ID,
    DFLASH_NUM_DRAFT_LAYERS,
    DFLASH_TARGET_LAYER_IDS,
    DFLASH_VARIANT,
    DFlashConfig,
    DFlashContract,
    DFlashTrainingConfig,
    apply_dflash_config,
    validate_dflash_model_config,
)

__all__ = [
    "DFlashConfig",
    "DFlashContract",
    "DFlashDraftModel",
    "DFlashDraftInputs",
    "DFlashDraftModelBase",
    "DFlashDraftOutput",
    "DFlashTrainingConfig",
    "DFLASH_BLOCK_SIZE",
    "DFLASH_CONTRACT",
    "DFLASH_MASK_TOKEN_ID",
    "DFLASH_NUM_DRAFT_LAYERS",
    "DFLASH_TARGET_LAYER_IDS",
    "DFLASH_VARIANT",
    "apply_dflash_config",
    "validate_dflash_model_config",
    "build_masked_block",
    "build_target_layer_ids",
    "extract_context_feature",
    "resolve_target_layer_ids",
    "sample_tokens",
]


def __getattr__(name: str):
    if name == "DFlashDraftModel":
        from .qwen3.model import DFlashDraftModel

        return DFlashDraftModel
    raise AttributeError(name)
