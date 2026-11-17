"""Exact fast kernels for the TubeSAM geometry stage.

Every function here returns *bit-identical* results to the reference implementation it
replaces (``backbone._dynamic_path_*_jump``, ``geometry.smooth_1d``,
``tube.odd_median_1d`` / ``tube.adaptive_width_from_energy``). Only loop structure changes:

* jump-penalty DP: Numba scalar loop with the same float32 arithmetic, the same
  out-of-range sentinel and the same first-maximum tie-breaking as ``np.argmax``
  (``njit(nogil=True, fastmath=False)``);
* odd-window running median: one vectorised ``np.median`` over a sliding-window view
  (the median of an odd window is one of its elements, so nothing is rounded);
* adaptive width: path points that share a clipped window are processed as one batch with
  the same ``np.mean`` / ``np.percentile`` reductions and the same grow rule.

Set the environment variable ``TUBESAM_REFERENCE=1`` to force the original code paths.
"""
from __future__ import annotations

import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:  # numba is optional (pip install -e ".[fast]")
    import numba as _nb
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    _nb = None
    HAVE_NUMBA = False


def reference_forced() -> bool:
    return os.environ.get("TUBESAM_REFERENCE", "0") not in ("", "0", "false", "False")


def use_fast(fast: bool | None) -> bool:
    """Resolve the ``fast`` flag: None means 'fast unless TUBESAM_REFERENCE is set'."""
    if fast is None:
        return not reference_forced()
    return bool(fast)


# --------------------------------------------------------------------------- running median
def median_odd_window(arr: np.ndarray, k: int) -> np.ndarray:
    """``np.median`` of every length-``k`` window of the edge-padded array (k odd).

    Returns float64 medians, exactly the values the per-window ``np.median`` loop produces.
    """
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.median(sliding_window_view(padded, k), axis=1)


# --------------------------------------------------------------------------- jump-penalty DP
def _dp_lines_jump_py(E2, first, costs, radius):
    """Jump-penalty DP over the rows of ``E2`` (steps, n), float32.

    Mirrors the reference exactly: candidates are float32(prev) - float32(cost), the
    out-of-range candidate is float32(-1e30) - cost (the ``_shift_parent`` sentinel), the
    first maximum over ascending deltas wins (strict '>'), and parents are clipped.
    """
    steps, n = E2.shape
    cur = np.empty(n, dtype=np.float32)
    nxt = np.empty(n, dtype=np.float32)
    parent = np.empty((steps, n), dtype=np.int32)
    for j in range(n):
        cur[j] = first[j]
        parent[0, j] = -1
    for t in range(1, steps):
        for j in range(n):
            best = np.float32(-np.inf)
            best_i = j
            lo = j - radius
            for k in range(2 * radius + 1):
                i = lo + k
                if i < 0 or i >= n:
                    v = np.float32(-1e30) - costs[k]
                else:
                    v = cur[i] - costs[k]
                if v > best:
                    best = v
                    best_i = i
            nxt[j] = E2[t, j] + best
            parent[t, j] = min(max(best_i, 0), n - 1)
        for j in range(n):
            cur[j] = nxt[j]
    end = 0
    bv = cur[0]
    for j in range(1, n):
        if cur[j] > bv:
            bv = cur[j]
            end = j
    return end, parent


if HAVE_NUMBA:
    _dp_lines_jump = _nb.njit(cache=True, nogil=True, fastmath=False)(_dp_lines_jump_py)
else:
    _dp_lines_jump = None


def _first_line_and_costs(E_line, n, transition_cost):
    edge_pen = np.linspace(0.0, 6.0, n, dtype=np.float32)
    edge_pen = np.minimum(edge_pen, edge_pen[::-1])
    radius = max(3, int(n * 0.08))
    deltas = np.arange(-radius, radius + 1, dtype=np.int32)
    costs = transition_cost(np.abs(deltas)).astype(np.float32)
    first = (E_line - np.float32(0.3) * edge_pen).astype(np.float32)
    return first, costs, radius


def dynamic_path_jump_fast(energy, orientation, transition_cost, kernel=None):
    """Exact replacement for ``_dynamic_path_{horizontal,vertical}_jump``.

    ``kernel`` defaults to the Numba kernel; tests may pass ``_dp_lines_jump_py``.
    """
    kernel = kernel or _dp_lines_jump
    if kernel is None:
        raise RuntimeError("numba is not installed; use the reference DP")
    E = energy.astype(np.float32)
    if orientation == "vertical":
        E2 = np.ascontiguousarray(E)          # steps = rows, n = columns
    else:
        E2 = np.ascontiguousarray(E.T)        # steps = columns, n = rows
    steps, n = E2.shape
    first, costs, radius = _first_line_and_costs(E2[0], n, transition_cost)
    end, parent = kernel(E2, first, costs, radius)
    p = np.empty(steps, dtype=np.int32)
    p[steps - 1] = end
    for t in range(steps - 1, 0, -1):
        p[t - 1] = parent[t, p[t]]
    if orientation == "vertical":
        return [(int(p[y]), int(y)) for y in range(steps)]
    return [(int(x), int(p[x])) for x in range(steps)]


# --------------------------------------------------------------------------- adaptive width
def _grow_batch(P, center, thr, weak, base_radius, max_expand, direction):
    """Vectorised ``grow()`` of the reference over points sharing one window shape."""
    n = P.shape[0]
    width = np.full(n, base_radius, dtype=np.int64)
    weak_used = np.zeros(n, dtype=bool)
    alive = np.ones(n, dtype=bool)
    for d in range(base_radius + 1, max_expand + 1):
        j = center + direction * d
        if j < 0 or j >= P.shape[1]:
            break
        val = P[:, j].astype(np.float64)            # float(profile[j]) in the reference
        strong = alive & (val >= thr)
        weak_ok = alive & ~strong & ~weak_used & (val >= weak)
        width[strong | weak_ok] = d
        weak_used = np.where(strong, False, np.where(weak_ok, True, weak_used))
        alive = strong | weak_ok
        if not alive.any():
            break
    return width


def point_widths_fast(e, path, orientation, base_radius, max_expand):
    """Raw (unsmoothed) left/right widths of every path point, batched by window shape."""
    h, w = e.shape[:2]
    pts = np.asarray(path, dtype=np.int64).reshape(-1, 2)
    xs, ys = pts[:, 0], pts[:, 1]
    n = len(pts)
    left = np.empty(n, dtype=np.int64)
    right = np.empty(n, dtype=np.int64)

    c = ys if orientation == "horizontal" else xs
    lim = (h if orientation == "horizontal" else w) - 1
    lo = np.maximum(0, c - max_expand)
    hi = np.minimum(lim, c + max_expand)
    L_all = hi - lo + 1
    cidx_all = c - lo
    keys = L_all * 64 + cidx_all                   # cidx < L <= 2*15+1 < 64
    for key in np.unique(keys):
        ii = np.nonzero(keys == key)[0]
        L = int(L_all[ii[0]])
        center = int(cidx_all[ii[0]])
        offs = np.arange(L)
        if orientation == "horizontal":
            P = e[lo[ii, None] + offs[None, :], xs[ii, None]]
        else:
            P = e[ys[ii, None], lo[ii, None] + offs[None, :]]
        c0 = max(0, center - 1)
        c1 = min(L, center + 2)
        center_ref = np.mean(P[:, c0:c1], axis=1).astype(np.float64)
        dist = np.abs(offs - center)
        sel = dist >= max(base_radius + 2, int(round(0.55 * max_expand)))
        if sel.sum() < 3:
            sel = dist >= base_radius + 1
        if sel.sum():
            bg = np.percentile(P[:, sel], 45, axis=1).astype(np.float64)
        else:
            bg = np.percentile(P, 35, axis=1).astype(np.float64)
        flat = center_ref <= bg + 1e-6
        thr = bg + 0.38 * (center_ref - bg)
        weak = bg + 0.18 * (center_ref - bg)
        lw = _grow_batch(P, center, thr, weak, base_radius, max_expand, -1)
        rw = _grow_batch(P, center, thr, weak, base_radius, max_expand, +1)
        lw[flat] = base_radius
        rw[flat] = base_radius
        left[ii] = lw
        right[ii] = rw
    return left.astype(np.int32), right.astype(np.int32)
