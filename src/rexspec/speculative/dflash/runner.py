"""DFlash algorithm runner.

Selects the model adapter from the target `model_type`, loads the draft, and
resolves the DFlash block size. It does not know model-structure details; those
live in the adapters.
"""

from __future__ import annotations

from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.speculative.base import SpecGeneration, SpecRunnerContext, SpeculativeRunner

from .adapters.base import DFlashModelAdapter, resolve_dflash_adapter


class DFlashRunner(SpeculativeRunner):
    def __init__(self) -> None:
        self.context: SpecRunnerContext | None = None
        self.adapter: DFlashModelAdapter | None = None

    def start(self, context: SpecRunnerContext) -> None:
        self.context = context
        model_type = _detect_model_type(context.target)
        self.adapter = resolve_dflash_adapter(model_type, context)
        self.adapter.load_draft()

    def generate(
        self,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
    ) -> SpecGeneration:
        if self.adapter is None or self.adapter.draft is None:
            raise RuntimeError("DFlashRunner.generate called before start.")
        block_size = int(
            request.method_config.get("block_size") or self.adapter.draft.block_size
        )
        return self.adapter.generate(
            request=request,
            input_ids=input_ids,
            stop_token_ids=stop_token_ids,
            block_size=block_size,
        )

    def close(self) -> None:
        self.adapter = None
        self.context = None


def _detect_model_type(target: Any) -> str:
    model_type = getattr(getattr(target, "config", None), "model_type", None)
    if not model_type:
        raise RuntimeError(
            "Cannot resolve DFlash model adapter: target.config.model_type is unset."
        )
    return str(model_type)
