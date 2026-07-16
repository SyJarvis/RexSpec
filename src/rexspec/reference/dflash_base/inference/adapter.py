"""Qwen3 adapter for the isolated dflash_base runner."""

from __future__ import annotations

from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.reference.dflash_base.qwen3 import (
    DFlashBaseDraftModel,
    dflash_base_generate,
)
from rexspec.speculative.base import SpecGeneration, SpecRunnerContext


class DFlashBaseQwen3Adapter:
    def __init__(self, context: SpecRunnerContext) -> None:
        self.context = context
        self.draft: Any | None = None

    def load_draft(self) -> None:
        if self.context.draft_model_path is None:
            raise RuntimeError(
                "dflash_base requires a draft model path (set backend.draft_model)."
            )
        self.draft = (
            DFlashBaseDraftModel.from_pretrained(
                self.context.draft_model_path,
                **self.context.model_kwargs,
            )
            .to(self.context.device)
            .eval()
        )

    def generate(
        self,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
        block_size: int,
    ) -> SpecGeneration:
        if self.draft is None:
            raise RuntimeError("DFlashBaseQwen3Adapter.generate called before load_draft.")
        return dflash_base_generate(
            draft=self.draft,
            target=self.context.target,
            input_ids=input_ids,
            max_new_tokens=request.max_tokens,
            stop_token_ids=stop_token_ids,
            temperature=request.temperature,
            block_size=block_size,
        )


__all__ = ["DFlashBaseQwen3Adapter"]
