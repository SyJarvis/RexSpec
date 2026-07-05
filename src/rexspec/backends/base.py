"""Inference backend contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class BackendRunContext:
    output_dir: str | Path
    seed: int = 42
    collect_artifacts: bool = False

    @property
    def artifact_dir(self) -> Path:
        return Path(self.output_dir) / "artifacts"


@dataclass(slots=True)
class GenerationRequest:
    prompt: str
    prompt_id: str
    model: str
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    stop: list[str] | None = None
    messages: list[dict[str, str]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SpeculativeGenerationRequest:
    prompt: str
    prompt_id: str
    target_model: str
    method_name: str
    integration_type: str
    candidate_type: str
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    stop: list[str] | None = None
    messages: list[dict[str, str]] | None = None
    method_config: dict[str, Any] = field(default_factory=dict)
    backend_config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationResult:
    prompt_id: str
    text: str
    finish_reason: str | None
    latency_s: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    output_token_ids: list[int] = field(default_factory=list)
    raw_response: dict[str, Any] | None = None
    backend_metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    trace: Any | None = None


class InferenceBackend(ABC):
    def prepare(self, context: BackendRunContext) -> None:
        self.context = context

    def start(self) -> None:
        return None

    def health_check(self) -> None:
        return None

    def close(self) -> None:
        return None

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    def generate_speculative(self, request: SpeculativeGenerationRequest) -> GenerationResult:
        raise NotImplementedError
