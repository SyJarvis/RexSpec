"""DeepSeek-V4 DFlash implementation."""

__all__ = [
    "DFlashLossResult",
    "DeepSeekV4DFlashDraftModel",
    "dflash_cross_entropy",
]


def __getattr__(name: str):
    if name == "DeepSeekV4DFlashDraftModel":
        from .model import DeepSeekV4DFlashDraftModel

        return DeepSeekV4DFlashDraftModel
    if name in {"DFlashLossResult", "dflash_cross_entropy"}:
        from .loss import DFlashLossResult, dflash_cross_entropy

        return {
            "DFlashLossResult": DFlashLossResult,
            "dflash_cross_entropy": dflash_cross_entropy,
        }[name]
    raise AttributeError(name)
