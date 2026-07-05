"""DeepSeek-V4-specific DFlash draft model adapter."""

from __future__ import annotations

from typing import Any

from ..base import DFlashDraftInputs, DFlashDraftModelBase, DFlashDraftOutput
from ..config import DFlashConfig


class DeepSeekV4DFlashDraftModel(DFlashDraftModelBase):
    """DFlash draft model for DeepSeek-V4 target models."""

    target_architecture = "deepseekv4"

    def __init__(self, dflash_config: DFlashConfig, **model_kwargs: Any) -> None:
        if dflash_config.target_architecture != self.target_architecture:
            raise ValueError(
                "DeepSeekV4DFlashDraftModel requires target_architecture='deepseekv4'."
            )
        super().__init__(dflash_config)
        self.model_kwargs = dict(model_kwargs)

    def forward_dflash(self, inputs: DFlashDraftInputs) -> DFlashDraftOutput:
        raise NotImplementedError(
            "DeepSeek-V4 DFlash forward is not implemented yet. "
            "This adapter reserves the architecture boundary for later porting."
        )


__all__ = ["DeepSeekV4DFlashDraftModel"]
