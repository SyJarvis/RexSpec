"""Evaluation trace data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalTrace:
    prompt_id: str
    method_name: str
    integration_type: str
    candidate_type: str
    target_model: str
    output_tokens: int | None
    latency_s: float
    proposed_tokens: int | None = None
    accepted_tokens: int | None = None
    rejected_tokens: int | None = None
    steps: int | None = None
    per_step: list[dict[str, Any]] = field(default_factory=list)
    backend_trace_available: bool = False
    trace_level: str = "request"
    metrics_source: str = "openai_compatible_response"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
