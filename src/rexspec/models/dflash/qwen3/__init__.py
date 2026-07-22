"""Qwen3 DFlash implementation."""

__all__ = [
    "DFlashGenerationResult",
    "DFlashGenerationStats",
    "DFlashLossResult",
    "DFlashDraftModel",
    "dflash_block_kl",
    "dflash_cross_entropy",
    "dflash_generate",
]


def __getattr__(name: str):
    if name == "DFlashDraftModel":
        from .model import DFlashDraftModel

        return DFlashDraftModel
    if name in {"DFlashGenerationResult", "DFlashGenerationStats", "dflash_generate"}:
        from .generation import DFlashGenerationResult, DFlashGenerationStats, dflash_generate

        return {
            "DFlashGenerationResult": DFlashGenerationResult,
            "DFlashGenerationStats": DFlashGenerationStats,
            "dflash_generate": dflash_generate,
        }[name]
    if name in {"DFlashLossResult", "dflash_block_kl", "dflash_cross_entropy"}:
        from .loss import DFlashLossResult, dflash_block_kl, dflash_cross_entropy

        return {
            "DFlashLossResult": DFlashLossResult,
            "dflash_block_kl": dflash_block_kl,
            "dflash_cross_entropy": dflash_cross_entropy,
        }[name]
    raise AttributeError(name)
