"""Resolve local model paths or download model snapshots from a configured hub."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_model_path(value: str | None, *, model_hub: str | None = None) -> str | None:
    if value is None:
        return None

    value = os.path.expanduser(os.path.expandvars(value))
    if Path(value).exists():
        return value

    hub = resolve_model_hub(model_hub)
    if hub == "huggingface":
        return download_huggingface(value)
    if hub == "modelscope":
        return download_modelscope(value)
    raise ValueError(f"Unsupported model hub: {hub!r}")


def resolve_model_hub(model_hub: str | None = None) -> str:
    hub = (model_hub or os.environ.get("MODEL_HUB") or "huggingface").lower()
    aliases = {
        "hf": "huggingface",
        "huggingface": "huggingface",
        "ms": "modelscope",
        "modelscope": "modelscope",
    }
    if hub not in aliases:
        raise ValueError("MODEL_HUB/--model-hub must be one of: huggingface, hf, modelscope, ms")
    return aliases[hub]


def download_huggingface(repo_id: str) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for HuggingFace downloads. "
            "Install it with `pip install huggingface_hub`."
        ) from exc

    return snapshot_download(
        repo_id=repo_id,
        cache_dir=os.environ.get("MODEL_CACHE"),
        revision=os.environ.get("MODEL_REVISION"),
    )


def download_modelscope(model_id: str) -> str:
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "modelscope is required for ModelScope downloads. "
            "Install it with `pip install modelscope`."
        ) from exc

    kwargs = {}
    if os.environ.get("MODEL_CACHE"):
        kwargs["cache_dir"] = os.environ["MODEL_CACHE"]
    if os.environ.get("MODEL_REVISION"):
        kwargs["revision"] = os.environ["MODEL_REVISION"]
    return snapshot_download(model_id=model_id, **kwargs)


__all__ = [
    "download_huggingface",
    "download_modelscope",
    "resolve_model_hub",
    "resolve_model_path",
]
