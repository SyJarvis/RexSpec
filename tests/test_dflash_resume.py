#!/usr/bin/env python
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from rexspec.train.dflash import (
    TrainDFlashArgs,
    _DistributedContext,
    _iter_rank_samples,
    _reconcile_train_log_for_resume,
    _resolve_wandb_run_id,
    _restore_trainer_state,
    _save_trainer_state,
)


class DFlashResumeTest(unittest.TestCase):
    def test_rank_iterator_resumes_at_consumed_sample(self) -> None:
        index = [{"id": idx} for idx in range(11)]
        context = _DistributedContext(rank=1, world_size=3, local_rank=1, is_distributed=True)

        uninterrupted = _iter_rank_samples(index, seed=17, dist_ctx=context)
        expected = [next(uninterrupted) for _ in range(9)]
        resumed = _iter_rank_samples(index, seed=17, dist_ctx=context, skip_samples=5)

        self.assertEqual([next(resumed) for _ in range(4)], expected[5:])

    def test_trainer_state_round_trip_and_old_checkpoint_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "checkpoint-000010"
            checkpoint.mkdir()
            model = torch.nn.Linear(2, 2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda step: max(0.1, 1.0 - step / 100),
            )
            for _ in range(10):
                optimizer.step()
                scheduler.step()
            expected_lr = optimizer.param_groups[0]["lr"]

            _save_trainer_state(
                checkpoint,
                optimizer,
                scheduler,
                10,
                torch,
                consumed_samples_by_rank=[43, 44],
                seen_samples_by_rank=[40, 40],
                wandb_run_id="run-123",
            )
            resumed_model = torch.nn.Linear(2, 2)
            resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=3e-4)
            resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
                resumed_optimizer,
                lambda step: max(0.1, 1.0 - step / 100),
            )
            restored = _restore_trainer_state(
                str(checkpoint),
                resumed_optimizer,
                resumed_scheduler,
                batch_size=4,
                world_size=2,
                torch_module=torch,
                is_main=False,
            )

            self.assertEqual(restored.global_step, 10)
            self.assertEqual(restored.consumed_samples_by_rank, [43, 44])
            self.assertEqual(restored.seen_samples_by_rank, [40, 40])
            self.assertEqual(restored.wandb_run_id, "run-123")
            self.assertEqual(resumed_scheduler.last_epoch, 10)
            self.assertAlmostEqual(resumed_optimizer.param_groups[0]["lr"], expected_lr)

            state = torch.load(checkpoint / "trainer_state.pt", map_location="cpu")
            state.pop("consumed_samples_per_rank")
            state.pop("seen_samples_per_rank")
            torch.save(state, checkpoint / "trainer_state.pt")
            fallback = _restore_trainer_state(
                str(checkpoint),
                resumed_optimizer,
                resumed_scheduler,
                batch_size=4,
                world_size=2,
                torch_module=torch,
                is_main=False,
            )
            self.assertEqual(fallback.consumed_samples_by_rank, [40, 40])
            self.assertEqual(fallback.seen_samples_by_rank, [40, 40])

    def test_resume_log_is_sorted_deduplicated_and_trimmed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train_log.jsonl"
            rows = [
                {"step": 1, "loss": 4.0},
                {"step": 2, "loss": 3.0},
                {"step": 4, "loss": 2.0},
                {"step": 2, "loss": 2.5},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            _reconcile_train_log_for_resume(path, global_step=2)

            actual = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(actual, [{"step": 1, "loss": 4.0}, {"step": 2, "loss": 2.5}])

    def test_wandb_run_id_is_persisted_and_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_wandb = SimpleNamespace(util=SimpleNamespace(generate_id=lambda: "generated-id"))
            first = TrainDFlashArgs(cache_dir="unused", output_dir=tmpdir)

            self.assertEqual(_resolve_wandb_run_id(first, fake_wandb), "generated-id")

            second = TrainDFlashArgs(cache_dir="unused", output_dir=tmpdir)
            self.assertEqual(_resolve_wandb_run_id(second, fake_wandb), "generated-id")
            self.assertEqual(second.wandb_run_id, "generated-id")


if __name__ == "__main__":
    unittest.main()
