"""Shared test data. Maps are generated once per seed to keep the suite fast."""

import os
from functools import lru_cache

import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"  # tests never open a real window

from firemind.world.generator import generate_world  # noqa: E402

SEEDS = (0, 1, 2, 3, 7, 21, 42, 99, 1234, 2024, 123456, 999999)
cached_world = lru_cache(maxsize=None)(generate_world)


@pytest.fixture(params=SEEDS)
def world(request):
    """Runs a test once for every seed."""
    return cached_world(request.param)


@pytest.fixture
def one_world():
    return cached_world(42)
