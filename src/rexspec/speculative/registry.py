"""Speculative algorithm registry.

Maps `request.method_name` to a concrete runner. This is the single algorithm
dispatch point; the backend calls `create_runner(name)` and knows nothing about
which algorithm or model it resolves to.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from .base import SpeculativeRunner


def _build_dflash_runner() -> SpeculativeRunner:
    from .dflash.runner import DFlashRunner

    return DFlashRunner()


def _build_dflash_base_runner() -> SpeculativeRunner:
    from rexspec.reference.dflash_base.inference import DFlashBaseRunner

    return DFlashBaseRunner()


_RUNNERS: dict[str, Callable[[], SpeculativeRunner]] = {
    "dflash": _build_dflash_runner,
    "dflash_base": _build_dflash_base_runner,
}


def register_runner(
    name: str,
    factory: Callable[[], SpeculativeRunner],
    *,
    replace: bool = False,
) -> None:
    """Register a speculative runner factory.

    External method packages can call this at import time. For config-only use,
    pass `method.runner: "package.module:RunnerClass"` and RexSpec will register
    the imported class under `method.name` automatically.
    """

    if not replace and name in _RUNNERS:
        raise ValueError(f"Speculative runner {name!r} is already registered.")
    _RUNNERS[name] = factory


def create_runner(name: str, *, import_path: str | None = None) -> SpeculativeRunner:
    if import_path is not None:
        _load_runner_import(name, import_path)
    try:
        factory = _RUNNERS[name]
    except KeyError:
        supported = ", ".join(sorted(_RUNNERS)) or "<none>"
        raise ValueError(
            f"Unsupported speculative method_name={name!r}. Supported: {supported}."
        ) from None
    runner = factory()
    if not isinstance(runner, SpeculativeRunner):
        raise TypeError(
            f"Speculative runner factory for {name!r} returned "
            f"{type(runner).__name__}, expected SpeculativeRunner."
        )
    return runner


def _load_runner_import(name: str, import_path: str) -> None:
    module_name, sep, object_name = import_path.partition(":")
    if not module_name:
        raise ValueError("method.runner must be 'module' or 'module:object'.")

    module = importlib.import_module(module_name)
    if not sep:
        return

    obj = _resolve_object(module, object_name)
    register_runner(name, _factory_from_object(obj), replace=True)


def _resolve_object(module: Any, object_path: str) -> Any:
    if not object_path:
        raise ValueError("method.runner object path cannot be empty.")
    obj = module
    for part in object_path.split("."):
        obj = getattr(obj, part)
    return obj


def _factory_from_object(obj: Any) -> Callable[[], SpeculativeRunner]:
    if isinstance(obj, type) and issubclass(obj, SpeculativeRunner):
        return obj
    if callable(obj):
        return obj
    raise TypeError(
        "method.runner object must be a SpeculativeRunner subclass or a factory callable."
    )
