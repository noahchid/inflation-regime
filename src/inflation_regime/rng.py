"""Reproducible, independent random streams keyed by purpose."""

import numpy as np


def make_rng(seed: int, *keys: int) -> np.random.Generator:
    """Generator for the stream identified by (seed, keys); keys name what it is used for."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(keys)))
