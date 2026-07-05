"""Qwen3.5-MoE DFlash adapter.

The MoE target mixes full and linear attention, so it uses a dedicated verifier
that only advances the target cache with committed tokens instead of rolling the
hybrid cache back. The draft class is shared with the dense Qwen3 path.
"""

from __future__ import annotations

from typing import Any

from rexspec.backends.base import SpeculativeGenerationRequest
from rexspec.models.dflash.qwen3 import Qwen3DFlashDraftModel
from rexspec.models.dflash.qwen3_moe.model import dflash_generate_qwen35_moe
from rexspec.speculative.base import SpecGeneration

from .base import DFlashModelAdapter


class Qwen35MoeDFlashAdapter(DFlashModelAdapter):
    """DFlash on a Qwen3.5-MoE target."""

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
            raise RuntimeError("Qwen35MoeDFlashAdapter.generate called before load_draft.")
        return dflash_generate_qwen35_moe(
            target=self.context.target,
            draft=self.draft,
            input_ids=input_ids,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            block_size=block_size,
            stop_token_ids=stop_token_ids,
            tokenizer=self.context.tokenizer,
        )
