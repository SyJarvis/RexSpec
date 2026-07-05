"""Speculative runner contracts shared across algorithms.

The backend depends only on these contracts. It never imports a concrete
algorithm or model implementation; those are resolved through the registry and
the per-algorithm model adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rexspec.backends.base import SpeculativeGenerationRequest
    from rexspec.config.schema import BackendConfig


@runtime_checkable
class SpecGenerationStats(Protocol):
    """Token-acceptance statistics consumed by the backend trace assembly."""

    acceptance_lengths: list[int]
    advance_lengths: list[int]
    num_steps: int
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    acceptance_rate: float
    avg_acceptance_length: float
    avg_advance_length: float


@runtime_checkable
class SpecGeneration(Protocol):
    """Normalized generation result returned by every speculative runner.

    Both `DFlashGenerationResult` and `Qwen35MoeDFlashResult` already satisfy
    this shape, so adapters can return them directly.
    """

    output_ids: Any
    num_input_tokens: int
    num_output_tokens: int
    stats: SpecGenerationStats
    time_to_first_token: float | None
    time_per_output_token: float | None


@dataclass(slots=True)
class SpecRunnerContext:
    """Runtime handles the backend hands to a runner when it starts.

    The backend owns loading of the target and tokenizer; the runner owns
    loading of its own draft/predictor via these handles.
    """

    target: Any
    tokenizer: Any
    torch: Any
    device: Any
    draft_model_path: str | None
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    backend_config: BackendConfig | None = None


class SpeculativeRunner(ABC):
    """Algorithm-level entry point.

    Responsible for algorithm selection details: loading the draft/predictor,
    resolving algorithm parameters, and dispatching to a model adapter. It must
    not encode model-structure differences directly.
    """

    @abstractmethod
    def start(self, context: SpecRunnerContext) -> None:
        """Bind the runtime context and load algorithm-specific weights."""

    @abstractmethod
    def generate(
        self,
        request: SpeculativeGenerationRequest,
        input_ids: Any,
        stop_token_ids: list[int] | None,
    ) -> SpecGeneration:
        """Run one speculative generation and return a normalized result."""

    def close(self) -> None:
        return None
