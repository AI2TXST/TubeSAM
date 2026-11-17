import numpy as np
from typing import List, Optional, Tuple

from . import _fast

SOFT_THRESHOLD = 3
BASE_SMOOTH_PENALTY = 2.5
EXCESS_QUADRATIC_PENALTY = 2.5


def _shift_parent(prev: np.ndarray, delta: int) -> np.ndarray:
    n = int(prev.shape[0])
    out = np.full(n, -1e30, dtype=np.float32)

    if n == 0 or abs(delta) >= n:
        return out

    if delta == 0:
        out[:] = prev
    elif delta > 0:
        out[:n-delta] = prev[delta:]
    else:
        d = -delta
        out[d:] = prev[:n-d]

    return out


def _transition_cost(delta_abs: np.ndarray) -> np.ndarray:
    d = delta_abs.astype(np.float32)
    excess = np.maximum(d - float(SOFT_THRESHOLD), 0.0)
    return (
        BASE_SMOOTH_PENALTY * d
        + EXCESS_QUADRATIC_PENALTY * (excess ** 2)
    )


def _dynamic_path_horizontal_jump(energy: np.ndarray):
    h, w = energy.shape[:2]
    E = energy.astype(np.float32)

    radius = max(3, int(h * 0.08))

    dp = np.full((h, w), -1e30, dtype=np.float32)
    parent = np.full((h, w), -1, dtype=np.int32)

    edge_pen = np.linspace(0.0, 6.0, h, dtype=np.float32)
    edge_pen = np.minimum(edge_pen, edge_pen[::-1])
    dp[:, 0] = E[:, 0] - 0.3 * edge_pen

    deltas = np.arange(-radius, radius + 1, dtype=np.int32)
    costs = _transition_cost(np.abs(deltas))
    idx = np.arange(h, dtype=np.int32)

    for x in range(1, w):
        prev = dp[:, x - 1]
        candidates = np.stack(
            [
                _shift_parent(prev, int(d)) - costs[j]
                for j, d in enumerate(deltas)
            ],
            axis=0,
        )

        best_j = np.argmax(candidates, axis=0)
        dp[:, x] = E[:, x] + candidates[best_j, idx]

        best_delta = deltas[best_j]
        parent[:, x] = np.clip(
            idx + best_delta,
            0,
            h - 1,
        )

    end_y = int(np.argmax(dp[:, w - 1]))
    path_y = np.zeros(w, dtype=np.int32)
    path_y[w - 1] = end_y

    for x in range(w - 1, 0, -1):
        path_y[x - 1] = parent[path_y[x], x]

    return [(int(x), int(path_y[x])) for x in range(w)]


def _dynamic_path_vertical_jump(energy: np.ndarray):
    h, w = energy.shape[:2]
    E = energy.astype(np.float32)

    radius = max(3, int(w * 0.08))

    dp = np.full((h, w), -1e30, dtype=np.float32)
    parent = np.full((h, w), -1, dtype=np.int32)

    edge_pen = np.linspace(0.0, 6.0, w, dtype=np.float32)
    edge_pen = np.minimum(edge_pen, edge_pen[::-1])
    dp[0, :] = E[0, :] - 0.3 * edge_pen

    deltas = np.arange(-radius, radius + 1, dtype=np.int32)
    costs = _transition_cost(np.abs(deltas))
    idx = np.arange(w, dtype=np.int32)

    for y in range(1, h):
        prev = dp[y - 1, :]
        candidates = np.stack(
            [
                _shift_parent(prev, int(d)) - costs[j]
                for j, d in enumerate(deltas)
            ],
            axis=0,
        )

        best_j = np.argmax(candidates, axis=0)
        dp[y, :] = E[y, :] + candidates[best_j, idx]

        best_delta = deltas[best_j]
        parent[y, :] = np.clip(
            idx + best_delta,
            0,
            w - 1,
        )

    end_x = int(np.argmax(dp[h - 1, :]))
    path_x = np.zeros(h, dtype=np.int32)
    path_x[h - 1] = end_x

    for y in range(h - 1, 0, -1):
        path_x[y - 1] = parent[y, path_x[y]]

    return [(int(path_x[y]), int(y)) for y in range(h)]


def dynamic_path_jump(
    energy: np.ndarray,
    orientation: str,
    fast: Optional[bool] = None,
):
    """Jump-penalty DP path. ``fast`` uses the exact Numba kernel when numba is installed.

    The fast and reference paths are bit-identical (see tests/test_exactness.py).
    """
    if _fast.use_fast(fast) and _fast.HAVE_NUMBA:
        return _fast.dynamic_path_jump_fast(energy, orientation, _transition_cost)
    if orientation == "vertical":
        return _dynamic_path_vertical_jump(energy)
    return _dynamic_path_horizontal_jump(energy)


def jump_fixed_path_from_energy(
    energy: np.ndarray,
    orientation: str,
    tube_module,
    fast: Optional[bool] = None,
):
    path = dynamic_path_jump(energy, orientation, fast=fast)

    # post-processing: median smoothing, gap bridging, continuity, and trimming
    path = tube_module.smooth_path_geometry(
        path,
        energy,
        orientation,
        k=17,
    )

    path_info = tube_module.bridge_low_confidence_gaps(
        path,
        energy,
        orientation,
    )

    path_info = tube_module.force_continuous_backbone(
        path,
        path_info,
    )

    path = tube_module.stabilize_bridge_geometry(
        path,
        path_info,
        energy,
        orientation,
    )

    keep_flags = path_info.get(
        "keep_flags",
        np.ones(len(path), dtype=bool),
    )

    kept = np.where(keep_flags)[0]

    if len(kept) >= 2:
        s = int(kept[0])
        e = int(kept[-1])
        path = path[s:e+1]

    return path
