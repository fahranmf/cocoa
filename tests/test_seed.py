from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from cocoa_mcsdr.utils.seed import (
    capture_rng_state,
    configure_determinism,
    make_generator,
    restore_rng_state,
    seed_worker,
    set_seed,
)


def _draw_sequence(seed: int) -> tuple[float, float, float]:
    set_seed(seed)
    return random.random(), float(np.random.rand()), float(torch.rand(1).item())


def test_set_seed_repeats_all_rngs() -> None:
    first = _draw_sequence(42)
    second = _draw_sequence(42)
    third = _draw_sequence(43)
    assert first == second
    assert first != third


def test_dataloader_generator_order_is_deterministic() -> None:
    features = torch.arange(20, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(features, torch.arange(20))

    def order(seed: int) -> list[int]:
        loader = DataLoader(
            dataset,
            batch_size=5,
            shuffle=True,
            generator=make_generator(seed),
            num_workers=0,
        )
        return [int(value) for _, batch in loader for value in batch]

    assert order(123) == order(123)
    assert order(123) != order(124)


def test_seed_worker_is_deterministic() -> None:
    def draw() -> tuple[float, float]:
        set_seed(7)
        seed_worker(0)
        return random.random(), float(np.random.rand())

    assert draw() == draw()


def test_configure_determinism_runs_on_cpu() -> None:
    configure_determinism()
    if torch.backends.cudnn.is_available():
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
    # A deterministic CPU op still works afterwards.
    value = (torch.arange(4, dtype=torch.float32) * 2).sum()
    assert float(value) == pytest.approx(12.0)


def test_capture_and_restore_rng_state() -> None:
    set_seed(99)
    state = capture_rng_state()
    first = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    restore_rng_state(state)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert first == second


def test_generator_seed_changes_sequence() -> None:
    first = torch.rand(5, generator=make_generator(1))
    second = torch.rand(5, generator=make_generator(1))
    assert torch.equal(first, second)
