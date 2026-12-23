"""Tests for the spatially blocked train/val/test split."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from data.dataset import block_split_indices, nonoverlapping_permutation

PS, STRIDE = 64, 32


def grid(n_rows=170, cols=(0, 32, 64, 96, 128, 160), drop_every=7):
    coords = [(r * STRIDE, c) for r in range(n_rows) for c in cols]
    # Irregular gaps, like patches removed for DEM nodata.
    return [rc for i, rc in enumerate(coords) if i % drop_every]


def overlaps(a, b):
    return abs(a[0] - b[0]) < PS and abs(a[1] - b[1]) < PS


@pytest.mark.parametrize("seed", [42, 7, 123, 1, 2])
def test_no_pixel_shared_across_splits(seed):
    coords = grid()
    tr, va, te, dropped = block_split_indices(coords, PS, seed=seed)
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    assert len(tr) + len(va) + len(te) + dropped == len(coords)
    for a_idx, b_idx in ((tr, va), (tr, te), (va, te)):
        for i in a_idx:
            for j in b_idx:
                assert not overlaps(coords[i], coords[j])


def test_split_sizes_are_reasonable():
    coords = grid()
    tr, va, te, dropped = block_split_indices(coords, PS, seed=42)
    n = len(coords)
    assert 0.07 * n < len(te) < 0.13 * n
    assert len(va) > 0.04 * n
    assert len(tr) > 0.6 * n


def test_deterministic_and_seed_dependent():
    coords = grid()
    assert block_split_indices(coords, PS, seed=3) == block_split_indices(coords, PS, seed=3)
    tests = {tuple(block_split_indices(coords, PS, seed=s)[2]) for s in range(10)}
    assert len(tests) > 1


def test_random_split_would_leak():
    """Sanity check of the premise: a random split of these patches shares pixels."""
    coords = grid()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(coords))
    tr, te = perm[: int(0.8 * len(coords))], perm[int(0.9 * len(coords)):]
    trs = set(map(tuple, np.asarray(coords)[tr]))
    leaked = sum(any((r + dr, c + dc) in trs for dr in (-32, 0, 32) for dc in (-32, 0, 32))
                 for r, c in np.asarray(coords)[te])
    assert leaked > 0.9 * len(te)


def test_folds_test_every_patch_exactly_once():
    coords = grid()
    seen = []
    for k in range(10):
        tr, va, te, _ = block_split_indices(coords, PS, seed=0, fold=k)
        assert set(tr).isdisjoint(te) and set(va).isdisjoint(te)
        for i in tr + va:
            for j in te:
                assert not overlaps(coords[i], coords[j])
        seen += te
    assert sorted(seen) == list(range(len(coords)))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_shuffle_partner_never_shares_a_pixel(seed):
    coords = grid()
    p = nonoverlapping_permutation(coords, PS, np.random.default_rng(seed))
    assert sorted(p.tolist()) == list(range(len(coords)))
    assert not any(overlaps(coords[i], coords[j]) for i, j in enumerate(p))
    again = nonoverlapping_permutation(coords, PS, np.random.default_rng(seed))
    assert (p == again).all()
