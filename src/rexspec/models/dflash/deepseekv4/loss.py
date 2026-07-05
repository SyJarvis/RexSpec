"""Loss helpers for DeepSeek-V4 DFlash training."""

from ..qwen3.loss import DFlashLossResult, dflash_cross_entropy

__all__ = ["DFlashLossResult", "dflash_cross_entropy"]
