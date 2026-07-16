"""Speculative runner for the isolated official-contract DFlash base."""

from __future__ import annotations

from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.speculative.base import (
    SpecGeneration,
    SpecRunnerContext,
    SpeculativeRunner,
)

from .adapter import DFlashBaseQwen3Adapter


class DFlashBaseRunner(SpeculativeRunner):
    def __init__(self) -> None:
        self.context: SpecRunnerContext | None = None
        self.adapter: DFlashBaseQwen3Adapter | None = None

    def start(self, context: SpecRunnerContext) -> None:
        model_type = getattr(getattr(context.target, "config", None), "model_type", None)
        if model_type != "qwen3":
            raise ValueError(
                "dflash_base currently supports target model_type='qwen3', "
                f"got {model_type!r}."
            )
        self.context = context
        self.adapter = DFlashBaseQwen3Adapter(context)
        self.adapter.load_draft()

    def generate(
        self,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
    ) -> SpecGeneration:
        if self.adapter is None or self.adapter.draft is None:
            raise RuntimeError("DFlashBaseRunner.generate called before start.")
        block_size = int(
            request.method_config.get("block_size")
            or self.adapter.draft.block_size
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


__all__ = ["DFlashBaseRunner"]
