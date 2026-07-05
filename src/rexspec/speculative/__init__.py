"""Inference-time speculative decoding runners.

This package is the runtime dispatch layer for speculative generation. It sits
between the inference backend and the model definitions in `rexspec.models`:

    Backend -> SpeculativeRunner (algorithm) -> ModelAdapter (model) -> generate

The backend depends only on `base` and `registry`; concrete algorithms and
model adapters are resolved lazily.
"""

from .base import (
    SpecGeneration,
    SpecGenerationStats,
    SpecRunnerContext,
    SpeculativeRunner,
)
from .registry import create_runner, register_runner

__all__ = [
    "SpecGeneration",
    "SpecGenerationStats",
    "SpecRunnerContext",
    "SpeculativeRunner",
    "create_runner",
    "register_runner",
]
