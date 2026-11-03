#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Frozen adaptive-width tube logic transferred from the CRACK500 validation study.

Only tube rasterization width is changed. The caller must provide the already-computed
energy map, path, and orientation from its original protocol. No GT is used here.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import numpy as np

from . import _fast


def odd_median_1d(values: np.ndarray, k: int = 9) -> np.ndarray:
    """Odd-window running median of integer widths (vectorised; identical to the loop)."""
    values = np.asarray(values, dtype=np.int32)
    if values.size == 0:
        return values
    if _fast.reference_forced():
        return odd_median_1d_reference(values, k)
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    if values.size < k:
        k = values.size if values.size % 2 == 1 else values.size - 1
    if k <= 1:
        return values.copy()
    return _fast.median_odd_window(values, k).astype(np.int32)


def odd_median_1d_reference(values: np.ndarray, k: int = 9) -> np.ndarray:
    values = np.asarray(values, dtype=np.int32)
    if values.size == 0:
        return values
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    if values.size < k:
        k = values.size if values.size % 2 == 1 else values.size - 1
    if k <= 1:
        return values.copy()
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    out = np.empty_like(values)
    for i in range(values.size):
        out[i] = int(np.median(padded[i:i + k]))
    return out


def adaptive_width_from_energy(
    energy: np.ndarray,
    path: List[Tuple[int, int]],
    orientation: str,
    base_radius: int = 1,
    fast: Optional[bool] = None,
):
    """Estimate asymmetric left/right tube widths around an existing fixed path.

    ``fast`` (default: on unless TUBESAM_REFERENCE=1) batches the per-point width search
    over points that share a window; the result is identical to the per-point loop.

    Frozen CRACK500 formulation:
      - no GT
      - no second energy map
      - no path modification
      - expansion must stay connected to the backbone
      - left/right width can differ
      - original radius=1 backbone tube is always retained
    """
    e = energy.astype(np.float32)
    h, w = e.shape[:2]

    if not path:
        return (
            np.zeros((h, w), dtype=np.uint8),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            {
                "mean_left_width": 0.0,
                "mean_right_width": 0.0,
                "mean_total_width": 0.0,
                "max_total_width": 0.0,
                "mean_width_gain_vs_r1": 0.0,
                "max_expand_cap": 0,
            },
        )

    cross_size = h if orientation == "horizontal" else w
    max_expand = max(base_radius + 1, min(15, int(round(0.18 * cross_size))))

    if _fast.use_fast(fast):
        left_widths, right_widths = _fast.point_widths_fast(
            e, path, orientation, base_radius, max_expand
        )
    else:
        left_widths, right_widths = _point_widths_reference(
            e, path, orientation, base_radius, max_expand
        )

    left_widths = odd_median_1d(np.asarray(left_widths, dtype=np.int32), k=9)
    right_widths = odd_median_1d(np.asarray(right_widths, dtype=np.int32), k=9)
    left_widths = np.clip(left_widths, base_radius, max_expand)
    right_widths = np.clip(right_widths, base_radius, max_expand)
    return _rasterize_tube(e, path, orientation, base_radius, max_expand, left_widths, right_widths)


def _point_widths_reference(e, path, orientation, base_radius, max_expand):
    """Original per-point width search (kept verbatim as the reference)."""
    h, w = e.shape[:2]
    left_widths = []
    right_widths = []

    for x, y in path:
        x = int(x)
        y = int(y)

        if orientation == "horizontal":
            lo = max(0, y - max_expand)
            hi = min(h - 1, y + max_expand)
            profile = e[lo:hi + 1, x]
            center_idx = y - lo
        else:
            lo = max(0, x - max_expand)
            hi = min(w - 1, x + max_expand)
            profile = e[y, lo:hi + 1]
            center_idx = x - lo

        c0 = max(0, center_idx - 1)
        c1 = min(profile.size, center_idx + 2)
        center_ref = float(np.mean(profile[c0:c1]))

        idx = np.arange(profile.size)
        dist = np.abs(idx - center_idx)
        outer = profile[dist >= max(base_radius + 2, int(round(0.55 * max_expand)))]
        if outer.size < 3:
            outer = profile[dist >= base_radius + 1]
        if outer.size:
            bg = float(np.percentile(outer, 45))
        else:
            bg = float(np.percentile(profile, 35))

        if center_ref <= bg + 1e-6:
            left_widths.append(base_radius)
            right_widths.append(base_radius)
            continue

        threshold = bg + 0.38 * (center_ref - bg)
        weak_threshold = bg + 0.18 * (center_ref - bg)

        def grow(direction: int) -> int:
            width = base_radius
            weak_used = False
            for d in range(base_radius + 1, max_expand + 1):
                j = center_idx + direction * d
                if j < 0 or j >= profile.size:
                    break
                val = float(profile[j])
                if val >= threshold:
                    width = d
                    weak_used = False
                    continue
                if (not weak_used) and val >= weak_threshold:
                    width = d
                    weak_used = True
                    continue
                break
            return int(width)

        left_widths.append(grow(-1))
        right_widths.append(grow(+1))

    return left_widths, right_widths


def _rasterize_tube(e, path, orientation, base_radius, max_expand, left_widths, right_widths):
    h, w = e.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for (x, y), wl, wr in zip(path, left_widths, right_widths):
        x, y, wl, wr = int(x), int(y), int(wl), int(wr)
        if orientation == "horizontal":
            ya = max(0, y - wl)
            yb = min(h - 1, y + wr)
            mask[ya:yb + 1, x] = 1
        else:
            xa = max(0, x - wl)
            xb = min(w - 1, x + wr)
            mask[y, xa:xb + 1] = 1

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    baseline = np.zeros_like(mask)
    if len(path) >= 2:
        pts = np.asarray(path, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            baseline, [pts], False, 1,
            thickness=2 * base_radius + 1,
            lineType=cv2.LINE_AA,
        )
        baseline = (baseline > 0).astype(np.uint8)
    elif len(path) == 1:
        x, y = path[0]
        cv2.circle(baseline, (int(x), int(y)), base_radius, 1, -1)

    mask = np.maximum(mask, baseline)
    total_width = left_widths + right_widths + 1
    stats = {
        "max_expand_cap": int(max_expand),
        "mean_left_width": float(left_widths.mean()) if left_widths.size else 0.0,
        "mean_right_width": float(right_widths.mean()) if right_widths.size else 0.0,
        "mean_total_width": float(total_width.mean()) if total_width.size else 0.0,
        "max_total_width": float(total_width.max()) if total_width.size else 0.0,
        "mean_width_gain_vs_r1": float(total_width.mean() - 3.0) if total_width.size else 0.0,
    }
    return mask, left_widths, right_widths, stats
