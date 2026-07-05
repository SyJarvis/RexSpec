"""Qwen3 (dense) DFlash adapter -- the Qwen3-8B reference path."""

from __future__ import annotations

from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.models.dflash.qwen3 import Qwen3DFlashDraftModel, dflash_generate
from rexspec.speculative.base import SpecGeneration

from .base import DFlashModelAdapter


class Qwen3DFlashAdapter(DFlashModelAdapter):
    """DFlash on a dense Qwen3 target (e.g. Qwen3-8B)."""

    def load_draft(self) -> None:
        draft_path = self._require_draft_path()
        self.draft = (
            Qwen3DFlashDraftModel.from_pretrained(draft_path, **self.context.model_kwargs)
            .to(self.context.device)
            .eval()
        )

    def generate(
        self,
        *,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
        block_size: int,
    ) -> SpecGeneration:
        if self.draft is None:
            raise RuntimeError("Qwen3DFlashAdapter.generate called before load_draft.")
        return dflash_generate(
            draft=self.draft,
            target=self.context.target,
            input_ids=input_ids,
            max_new_tokens=request.max_tokens,
            stop_token_ids=stop_token_ids,
            temperature=request.temperature,
            block_size=block_size,
        )
