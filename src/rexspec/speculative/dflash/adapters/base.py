"""DFlash model adapters.

Each adapter isolates the model-structure differences of the DFlash algorithm:
which draft class to load and which generation implementation to run. The
adapter registry maps a target `model_type` to its adapter, so the DFlash runner
never branches on the concrete model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.speculative.base import SpecGeneration, SpecRunnerContext


class DFlashModelAdapter(ABC):
    """Model-specific DFlash implementation.

    Holds the runtime context and the loaded draft, and runs generation using
    the model's own DFlash path.
    """

    def __init__(self, context: SpecRunnerContext) -> None:
        self.context = context
        self.draft: Any | None = None

    @abstractmethod
    def load_draft(self) -> None:
        """Load and store the draft model on `self.draft`."""

    @abstractmethod
    def generate(
        self,
        *,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
        block_size: int,
    ) -> SpecGeneration:
        """Run the model-specific DFlash generation."""

    def _require_draft_path(self) -> str:
        if self.context.draft_model_path is None:
            raise RuntimeError(
                "DFlash speculative generation requires a draft model path "
                "(set backend.draft_model)."
            )
        return self.context.draft_model_path


def _build_qwen3_adapter(context: SpecRunnerContext) -> DFlashModelAdapter:
    from .qwen3 import Qwen3DFlashAdapter

    return Qwen3DFlashAdapter(context)


def _build_qwen3_moe_adapter(context: SpecRunnerContext) -> DFlashModelAdapter:
    from .qwen3_moe import Qwen35MoeDFlashAdapter

    return Qwen35MoeDFlashAdapter(context)


_ADAPTERS: dict[str, Callable[[SpecRunnerContext], DFlashModelAdapter]] = {
    "qwen3": _build_qwen3_adapter,
    "qwen3_5_moe": _build_qwen3_moe_adapter,
}


def resolve_dflash_adapter(model_type: str, context: SpecRunnerContext) -> DFlashModelAdapter:
    try:
        factory = _ADAPTERS[model_type]
    except KeyError:
        supported = ", ".join(sorted(_ADAPTERS)) or "<none>"
        raise ValueError(
            f"DFlash has no model adapter for target model_type={model_type!r}. "
            f"Supported: {supported}."
        ) from None
    return factory(context)
