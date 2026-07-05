"""Configuration schema for RexSpec evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


EvalMode = Literal["baseline", "external_speculative", "integrated_speculative", "speculative", "compare"]


@dataclass(slots=True)
class ProjectConfig:
    name: str
    output_dir: str
    seed: int = 42


@dataclass(slots=True)
class BackendConfig:
    type: str
    target_model: str
    endpoint: str | None = None
    draft_model: str | None = None
    tokenizer: str | None = None
    runner: str | None = None
    device: str | None = None
    dtype: str = "bfloat16"
    attn_implementation: str | None = None
    timeout_s: float = 300.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)
    launch: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MethodConfig:
    name: str = "baseline"
    runner: str | None = None
    family: str = "none"
    candidate_type: str = "none"
    draft_checkpoint: str | None = None
    requires_target_hidden_states: bool = False
    requires_custom_backend_runner: bool = False
    shares_target_kv_cache: bool = False
    config: dict[str, Any] = field(default_factory=dict)
    backend_config: dict[str, Any] = field(default_factory=dict)

    @property
    def integration_type(self) -> str:
        if self.family in {"external_drafter", "integrated_predictor"}:
            return self.family
        return "baseline"


@dataclass(slots=True)
class BenchmarkConfig:
    name: str
    path: str | None = None
    source: str | None = None
    url: str | None = None
    file: str | None = None
    split: str | None = None
    subset: str | None = None
    config_name: str | None = None
    task_type: str | None = None
    adapter: str | None = None
    scorer: str | None = None
    prompt_field: str | None = None
    reference_field: str | None = None
    cache_dir: str | None = None
    max_samples: int | None = None
    shuffle: bool = False


@dataclass(slots=True)
class GenerationConfig:
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    stop: list[str] | None = None


@dataclass(slots=True)
class MetricsConfig:
    collect_trace: bool = True
    score_quality: bool = False


@dataclass(slots=True)
class EvalConfig:
    project: ProjectConfig
    backend: BackendConfig
    benchmark: BenchmarkConfig
    generation: GenerationConfig
    method: MethodConfig = field(default_factory=MethodConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "EvalConfig":
        return cls(
            project=ProjectConfig(**values["project"]),
            backend=BackendConfig(**values["backend"]),
            method=MethodConfig(**values.get("method", {})),
            benchmark=BenchmarkConfig(**values["benchmark"]),
            generation=GenerationConfig(**values["generation"]),
            metrics=MetricsConfig(**values.get("metrics", {})),
        )
