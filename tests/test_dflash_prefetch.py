#!/usr/bin/env python
from __future__ import annotations

import time
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from rexspec.train.dflash import (
    _HiddenStateFetchError,
    _TrainingSampleLoader,
    _VLLMOnlineHiddenStateSource,
)


class _SlowSource:
    def __init__(self, delay: float = 0.03, fail_id: int | None = None) -> None:
        self.delay = delay
        self.fail_id = fail_id
        self.devices: list[Any] = []

    def load(
        self,
        entry: dict[str, Any],
        *,
        device: Any,
        dtype: Any,
        torch_module: Any,
    ) -> dict[str, Any]:
        del dtype, torch_module
        time.sleep(self.delay)
        self.devices.append(device)
        if entry["id"] == self.fail_id:
            raise _HiddenStateFetchError(f"failed {entry['id']}")
        return {"id": entry["id"]}


class DFlashPrefetchTest(unittest.TestCase):
    def test_online_source_rejects_prefix_cached_partial_hidden_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            save_file(
                {
                    "token_ids": torch.tensor([1, 2, 3, 4]),
                    "hidden_states": torch.zeros(3, 2, 8),
                },
                cache_dir / "hs_0.safetensors",
            )
            source = _VLLMOnlineHiddenStateSource(
                index=[],
                endpoint="http://unused",
                model=None,
                hidden_states_dir=cache_dir,
                include_verifier_last_layer=True,
                on_generate="cache",
                request_timeout=1,
                max_retries=0,
                target_layer_ids=[1],
            )

            with self.assertRaisesRegex(
                ValueError,
                "Prefix caching must be disabled",
            ):
                source.load(
                    {"sample_index": 0, "input_ids": [1, 2, 3, 4]},
                    device="cpu",
                    dtype=torch.float32,
                    torch_module=torch,
                )

    def test_prefetch_preserves_order_and_loads_on_cpu(self) -> None:
        source = _SlowSource(delay=0.001)
        loader = _TrainingSampleLoader(
            iter({"id": idx} for idx in range(5)),
            source,
            device="cuda:0",
            dtype=None,
            torch_module=None,
            prefetch_depth=2,
        )
        try:
            actual = [next(loader).shard["id"] for _ in range(5)]
        finally:
            loader.close()

        self.assertEqual(actual, list(range(5)))
        self.assertEqual(source.devices, ["cpu"] * 5)

    def test_depth_zero_keeps_synchronous_device_path(self) -> None:
        source = _SlowSource(delay=0)
        loader = _TrainingSampleLoader(
            iter([{"id": 0}]),
            source,
            device="cuda:3",
            dtype=None,
            torch_module=None,
            prefetch_depth=0,
        )
        try:
            prepared = next(loader)
        finally:
            loader.close()

        self.assertEqual(prepared.shard["id"], 0)
        self.assertEqual(source.devices, ["cuda:3"])

    def test_fetch_error_is_returned_in_order(self) -> None:
        source = _SlowSource(delay=0, fail_id=1)
        loader = _TrainingSampleLoader(
            iter({"id": idx} for idx in range(3)),
            source,
            device="cuda:0",
            dtype=None,
            torch_module=None,
            prefetch_depth=2,
        )
        try:
            first = next(loader)
            failed = next(loader)
            third = next(loader)
        finally:
            loader.close()

        self.assertEqual(first.entry["id"], 0)
        self.assertIsNone(first.fetch_error)
        self.assertEqual(failed.entry["id"], 1)
        self.assertIsInstance(failed.fetch_error, _HiddenStateFetchError)
        self.assertEqual(third.entry["id"], 2)

    def test_pending_prefetches_are_not_counted_as_consumed(self) -> None:
        yielded = 0

        def entries():
            nonlocal yielded
            for idx in range(10):
                yielded += 1
                yield {"id": idx}

        loader = _TrainingSampleLoader(
            entries(),
            _SlowSource(delay=0),
            device="cuda:0",
            dtype=None,
            torch_module=None,
            prefetch_depth=2,
        )
        consumed = 0
        try:
            next(loader)
            consumed += 1
            self.assertGreater(yielded, consumed)
        finally:
            loader.close()

        self.assertEqual(consumed, 1)

    def test_prefetch_overlaps_fetch_with_consumer_work(self) -> None:
        def elapsed(prefetch_depth: int) -> float:
            source = _SlowSource(delay=0.03)
            started = time.perf_counter()
            loader = _TrainingSampleLoader(
                iter({"id": idx} for idx in range(5)),
                source,
                device="cuda:0",
                dtype=None,
                torch_module=None,
                prefetch_depth=prefetch_depth,
            )
            try:
                for _ in range(5):
                    next(loader)
                    time.sleep(0.03)
            finally:
                loader.close()
            return time.perf_counter() - started

        synchronous = elapsed(prefetch_depth=0)
        prefetched = elapsed(prefetch_depth=2)

        self.assertLess(prefetched, synchronous * 0.8)


if __name__ == "__main__":
    unittest.main()
