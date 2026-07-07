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
from .config import DFlashConfig, DFlashTrainingConfig

__all__ = [
    "DFlashConfig",
    "DFlashDraftInputs",
    "DFlashDraftModelBase",
    "DFlashDraftOutput",
    "DFlashTrainingConfig",
    "build_masked_block",
    "build_target_layer_ids",
    "extract_context_feature",
    "resolve_target_layer_ids",
    "sample_tokens",
    "Qwen3DFlashDraftModel"
]


def __getattr__(name: str):
    if name == "Qwen3DFlashDraftModel":
        from .qwen3.model import Qwen3DFlashDraftModel

        return Qwen3DFlashDraftModel
    raise AttributeError(name)
