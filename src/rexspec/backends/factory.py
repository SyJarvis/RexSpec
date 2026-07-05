"""Backend construction helpers."""

from __future__ import annotations

from rexspec.config.schema import BackendConfig

from .base import InferenceBackend
from .vllm import VLLMBackend


def create_backend(config: BackendConfig) -> InferenceBackend:
    if config.type == "vllm":
        return VLLMBackend(config)
    if config.type == "transformers":
        from .transformers import TransformersBackend

        return TransformersBackend(config)
    if config.type == "sglang":
        from .sglang import SGLangBackend

        return SGLangBackend(config)
    raise ValueError(f"Unsupported backend.type={config.type!r}.")

