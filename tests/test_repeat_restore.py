# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""Restoring a RepeatDataset with a fractional number of repeats must behave like the live run.

A checkpoint taken right after the last sample of the fractional repetition stores
``_index == stop_after``. The live run then resets ``_index`` to 0 when the pass ends; a run
restored from that checkpoint must do the same, otherwise the next pass yields nothing.
"""

import unittest
from typing import Any, Dict, Iterator, List

from megatron.energon import WorkerConfig
from megatron.energon.flavors.base_dataset import SavableDataset
from megatron.energon.wrappers.blend_dataset import BlendDataset
from megatron.energon.wrappers.repeat_dataset import RepeatDataset


class _ListDataset(SavableDataset[int]):
    """An in-memory dataset that resumes from its saved position and restarts when exhausted."""

    _savable_fields = ("_pos",)

    def __init__(self, items: List[int], *, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.items = items
        self.reset_state_own()

    def reset_state_own(self) -> None:
        self._pos = 0

    def len_worker(self, worker_idx: int | None = None) -> int:
        return len(self.items)

    def worker_has_samples(self) -> bool:
        return len(self.items) > 0

    def __iter__(self) -> Iterator[int]:
        while self._pos < len(self.items):
            self._pos += 1
            yield self.items[self._pos - 1]
        self._pos = 0

    def config(self) -> Dict[str, Any]:
        return {"type": type(self).__qualname__, "items": self.items}

    def __str__(self) -> str:
        return f"_ListDataset({self.items})"


class _Driver:
    """Steps a dataset the way a loader worker does: activate the worker config around next()."""

    def __init__(self, worker_config: WorkerConfig):
        self.worker_config = worker_config
        self.sample_index = 0

    def step(self, it: Iterator[Any]) -> Any:
        self.worker_config.worker_activate(self.sample_index)
        try:
            return next(it)
        finally:
            self.worker_config.worker_deactivate()
            self.sample_index += 1

    def drain(self, it: Iterator[Any]) -> List[Any]:
        out = []
        while True:
            try:
                out.append(self.step(it))
            except StopIteration:
                return out


class TestRepeatRestore(unittest.TestCase):
    def setUp(self):
        self.worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

    def _repeat(self, repeats: float) -> RepeatDataset:
        return RepeatDataset(
            _ListDataset(list(range(10)), worker_config=self.worker_config),
            repeats=repeats,
            worker_config=self.worker_config,
        )

    def test_restore_after_last_sample_of_fractional_repetition(self):
        for repeats in (0.5, 1.5):
            with self.subTest(repeats=repeats):
                drv = _Driver(self.worker_config)
                live = self._repeat(repeats)

                # Live run: stop right after the last sample of the pass and save there.
                it = iter(live)
                for _ in range(int(10 * repeats)):
                    drv.step(it)
                saved = live.save_state()
                self.assertEqual(saved["_index"], 5)  # == stop_after
                self.assertEqual(drv.drain(it), [])
                live_end_of_pass = live.save_state()
                live_next = drv.drain(iter(live))

                restored = self._repeat(repeats)
                restored.restore_state(saved)
                # The restored pass is over too: nothing is left in it.
                self.assertEqual(drv.drain(iter(restored)), [])
                # It ends the pass in the same state as the live run (``_index`` back to 0).
                self.assertEqual(restored.save_state(), live_end_of_pass)
                # And yields the same samples in the next pass.
                self.assertEqual(drv.drain(iter(restored)), live_next)
                self.assertNotEqual(live_next, [])

    def test_blend_restored_after_member_ends_matches_live_run(self):
        """A blend restored right after a fractional member's last sample replays the live run.

        BlendDataset resets its ``exhausted`` flags at the end of each pass and iterates every
        member again. A member left with a stale ``_index`` yields nothing in later passes, and its
        first draw consumes a random choice, so every later sample differs from the live run.
        """

        def build() -> BlendDataset:
            short = RepeatDataset(
                _ListDataset([0, 1, 2, 3], worker_config=self.worker_config),
                repeats=0.5,
                worker_config=self.worker_config,
            )
            long = RepeatDataset(
                _ListDataset(list(range(100, 120)), worker_config=self.worker_config),
                repeats=1,
                worker_config=self.worker_config,
            )
            return BlendDataset((short, 1.0), (long, 1.0), worker_config=self.worker_config)

        drv = _Driver(self.worker_config)
        live = build()
        it = iter(live)
        first_pass, states = [], []
        while True:
            try:
                first_pass.append(drv.step(it))
            except StopIteration:
                break
            states.append(live.save_state())
        # Save right after the short member yields its last sample of the pass (sample 1).
        cut = first_pass.index(1)
        self.assertLess(cut, len(first_pass) - 1, "the short member must end mid-pass")
        live_rest = first_pass[cut + 1 :]
        live_next = drv.drain(iter(live))
        # The short member contributes to the next pass of the live run.
        self.assertTrue({2, 3} <= set(live_next))

        restored = build()
        restored.restore_state(states[cut])
        restored_rest = drv.drain(iter(restored))
        restored_next = drv.drain(iter(restored))

        self.assertEqual(restored_rest, live_rest)
        self.assertEqual(restored_next, live_next)


if __name__ == "__main__":
    unittest.main()
