"""Bit-exactness of the fast geometry against the original (reference) implementation.

    pip install -e ".[fast,test]"
    pytest -q tests

Without numba the DP is checked through the pure-Python version of the same kernel on
small maps (slow but identical logic); with numba the compiled kernel is checked as well.
"""
import zlib

import numpy as np
import pytest

from tubesam import _fast, backbone, geometry, tube

ORIENTATIONS = ("horizontal", "vertical")
SHAPES = [(2, 2), (2, 9), (9, 2), (5, 40), (40, 5), (31, 47), (60, 52), (90, 120)]


def _seed(*key):
    return zlib.crc32(repr(key).encode())


def _energy(kind, h, w, seed):
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return rng.integers(0, 256, (h, w)).astype(np.uint8)
    if kind == "plateau":            # few levels -> many exact ties in the DP
        return (rng.integers(0, 3, (h, w)) * 60).astype(np.uint8)
    if kind == "constant":
        return np.full((h, w), 37, dtype=np.uint8)
    if kind == "crack":              # bright wandering curve on a noisy background
        e = rng.normal(40, 12, (h, w))
        y = h / 2.0
        for x in range(w):
            y = float(np.clip(y + rng.normal(0, 0.8), 0, h - 1))
            e[int(round(y)), x] += 160
            if 0 < int(round(y)) < h - 1:
                e[int(round(y)) - 1, x] += 70
                e[int(round(y)) + 1, x] += 70
        return np.clip(e, 0, 255).astype(np.uint8)
    raise ValueError(kind)


KINDS = ("noise", "plateau", "constant", "crack")


def _reference_dp(e, orientation):
    if orientation == "vertical":
        return backbone._dynamic_path_vertical_jump(e)
    return backbone._dynamic_path_horizontal_jump(e)


# ------------------------------------------------------------------ DP kernel
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_dp_python_kernel_matches_reference(kind, shape, orientation):
    e = _energy(kind, *shape, seed=_seed(kind, shape))
    ref = _reference_dp(e, orientation)
    got = _fast.dynamic_path_jump_fast(e, orientation, backbone._transition_cost,
                                       kernel=_fast._dp_lines_jump_py)
    assert got == ref


@pytest.mark.skipif(not _fast.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES + [(150, 217), (250, 456)])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_dp_numba_kernel_matches_reference(kind, shape, orientation):
    e = _energy(kind, *shape, seed=_seed(kind, shape, 1))
    assert backbone.dynamic_path_jump(e, orientation, fast=True) == _reference_dp(e, orientation)


# ------------------------------------------------------------------ running medians
@pytest.mark.parametrize("n", [0, 1, 2, 5, 9, 10, 17, 64, 301])
@pytest.mark.parametrize("k", [1, 2, 9, 17])
def test_smooth_1d_matches_reference(n, k):
    rng = np.random.default_rng(n * 31 + k)
    for arr in (rng.normal(0, 50, n).astype(np.float32),
                rng.integers(0, 4, n).astype(np.float32)):
        a = geometry.smooth_1d(arr, k)
        b = geometry.smooth_1d_reference(arr, k)
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 8, 9, 10, 57])
def test_odd_median_matches_reference(n):
    v = np.random.default_rng(n).integers(1, 15, n).astype(np.int32)
    a = tube.odd_median_1d(v, 9)
    b = tube.odd_median_1d_reference(v, 9)
    assert a.dtype == b.dtype and np.array_equal(a, b)


# ------------------------------------------------------------------ full geometry
def _geometry(e, orientation, fast, monkeypatch):
    with monkeypatch.context() as m:
        if not fast:
            m.setenv("TUBESAM_REFERENCE", "1")
        if fast and not _fast.HAVE_NUMBA:     # exercise the fast DP logic without numba
            m.setattr(backbone, "dynamic_path_jump",
                      lambda en, o, fast=None: _fast.dynamic_path_jump_fast(
                          en, o, backbone._transition_cost, kernel=_fast._dp_lines_jump_py))
        path = backbone.jump_fixed_path_from_energy(e, orientation, geometry, fast=fast)
        out = tube.adaptive_width_from_energy(e, path, orientation, base_radius=1, fast=fast)
    return path, out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(5, 40), (31, 47), (60, 52), (90, 120)])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_tube_matches_reference(kind, shape, orientation, monkeypatch):
    e = _energy(kind, *shape, seed=_seed(kind, shape, 2))
    p_ref, (m_ref, l_ref, r_ref, s_ref) = _geometry(e, orientation, False, monkeypatch)
    p_new, (m_new, l_new, r_new, s_new) = _geometry(e, orientation, True, monkeypatch)
    assert p_new == p_ref
    assert np.array_equal(m_new, m_ref) and m_new.dtype == m_ref.dtype
    assert np.array_equal(l_new, l_ref) and np.array_equal(r_new, r_ref)
    assert s_new == s_ref
