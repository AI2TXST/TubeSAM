from typing import List, Optional, Tuple, Dict
import cv2
import numpy as np

from . import _fast


def smooth_1d(arr: np.ndarray, k: int = 9) -> np.ndarray:
    """Running median with an odd window and edge padding.

    The fast path evaluates all windows in one vectorised ``np.median`` call; for an odd
    window the median is an element of the window, so it is identical to the loop.
    """
    if len(arr) == 0:
        return arr
    if _fast.reference_forced():
        return smooth_1d_reference(arr, k)
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    return _fast.median_odd_window(arr, k).astype(np.float32)


def smooth_1d_reference(arr: np.ndarray, k: int = 9) -> np.ndarray:
    if len(arr) == 0:
        return arr
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for i in range(len(arr)):
        out[i] = np.median(padded[i:i + k])
    return out



def find_true_runs(flags: np.ndarray, min_len: int = 5) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, v in enumerate(flags):
        if bool(v) and start is None:
            start = i
        elif (not bool(v)) and start is not None:
            if i - start >= min_len:
                runs.append((start, i - 1))
            start = None
    if start is not None and len(flags) - start >= min_len:
        runs.append((start, len(flags) - 1))
    return runs


def bridge_low_confidence_gaps(
    path: List[Tuple[int, int]],
    energy: np.ndarray,
    orientation: str,
    max_gap_frac: float = 0.30,
    max_gap_px: int = 260,
    min_run_len: int = 6,
) -> Dict[str, np.ndarray]:
    n = len(path)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return {
            "keep_flags": empty,
            "high_flags": empty,
            "bridge_flags": empty,
            "path_energy": np.zeros(0, dtype=np.float32),
            "path_energy_smooth": np.zeros(0, dtype=np.float32),
            "runs": [],
        }

    path_energy = np.array([energy[y, x] for x, y in path], dtype=np.float32)
    path_energy_smooth = smooth_1d(path_energy, k=9)
    high_thr = max(35.0, float(np.percentile(path_energy_smooth, 55)))
    high_flags = path_energy_smooth >= high_thr

    close_gap = max(2, min(8, int(n * 0.015)))
    false_runs = find_true_runs(~high_flags, min_len=1)
    closed = high_flags.copy()
    for a, b in false_runs:
        gap_len = b - a + 1
        if gap_len <= close_gap:
            left_ok = a > 0 and high_flags[a - 1]
            right_ok = b < n - 1 and high_flags[b + 1]
            if left_ok and right_ok:
                closed[a:b + 1] = True
    high_flags = closed
    runs = find_true_runs(high_flags, min_len=min_run_len)

    keep_flags = high_flags.copy()
    bridge_flags = np.zeros(n, dtype=bool)
    if len(runs) <= 1:
        return {
            "keep_flags": keep_flags,
            "high_flags": high_flags,
            "bridge_flags": bridge_flags,
            "path_energy": path_energy,
            "path_energy_smooth": path_energy_smooth,
            "runs": runs,
        }

    max_gap = min(int(n * max_gap_frac), int(max_gap_px))
    max_gap = max(max_gap, 8)

    for r1, r2 in zip(runs[:-1], runs[1:]):
        a1, a2 = r1
        b1, b2 = r2
        gap_start = a2 + 1
        gap_end = b1 - 1
        gap_len = gap_end - gap_start + 1
        if gap_len <= 0 or gap_len > max_gap:
            continue

        x_left, y_left = path[a2]
        x_right, y_right = path[b1]
        if orientation == "horizontal":
            lateral_shift = abs(y_right - y_left)
            max_lateral_shift = max(4, int(energy.shape[0] * 0.20))
        else:
            lateral_shift = abs(x_right - x_left)
            max_lateral_shift = max(4, int(energy.shape[1] * 0.20))
        if lateral_shift > max_lateral_shift:
            continue

        gap_energy = path_energy_smooth[gap_start:gap_end + 1]
        left_ref = path_energy_smooth[max(0, a2 - min_run_len):a2 + 1]
        right_ref = path_energy_smooth[b1:min(n, b1 + min_run_len)]
        if len(left_ref) == 0 or len(right_ref) == 0:
            continue
        local_ref = 0.5 * (float(np.mean(left_ref)) + float(np.mean(right_ref)))
        if local_ref <= 1e-6:
            continue
        if float(np.mean(gap_energy)) < 0.35 * local_ref:
            continue

        bridge_flags[gap_start:gap_end + 1] = True
        keep_flags[gap_start:gap_end + 1] = True

    return {
        "keep_flags": keep_flags,
        "high_flags": high_flags,
        "bridge_flags": bridge_flags,
        "path_energy": path_energy,
        "path_energy_smooth": path_energy_smooth,
        "runs": runs,
    }


def force_continuous_backbone(path: List[Tuple[int, int]], path_info: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    n = len(path)
    if n == 0:
        return path_info
    high_flags = path_info["high_flags"].copy()
    keep_flags = path_info["keep_flags"].copy()
    bridge_flags = path_info["bridge_flags"].copy()
    reliable_idxs = np.where(high_flags)[0]
    if len(reliable_idxs) >= 2:
        start = int(reliable_idxs[0])
        end = int(reliable_idxs[-1])
        keep_flags[start:end + 1] = True
        bridge_flags[start:end + 1] = bridge_flags[start:end + 1] | (~high_flags[start:end + 1])
    else:
        keep_flags[:] = True
        bridge_flags[:] = ~high_flags
    new_info = dict(path_info)
    new_info["keep_flags"] = keep_flags
    new_info["bridge_flags"] = bridge_flags
    new_info["forced_continuity"] = True
    return new_info


def smooth_path_geometry(path: List[Tuple[int, int]], energy: np.ndarray, orientation: str, k: int = 17) -> List[Tuple[int, int]]:
    if len(path) == 0:
        return path
    h, w = energy.shape[:2]
    if orientation == "horizontal":
        xs = np.array([p[0] for p in path], dtype=np.int32)
        ys = np.array([p[1] for p in path], dtype=np.float32)
        ys_s = smooth_1d(ys, k=k)
        ys_s = np.clip(np.round(ys_s).astype(np.int32), 0, h - 1)
        return [(int(xs[i]), int(ys_s[i])) for i in range(len(path))]
    xs = np.array([p[0] for p in path], dtype=np.float32)
    ys = np.array([p[1] for p in path], dtype=np.int32)
    xs_s = smooth_1d(xs, k=k)
    xs_s = np.clip(np.round(xs_s).astype(np.int32), 0, w - 1)
    return [(int(xs_s[i]), int(ys[i])) for i in range(len(path))]


def stabilize_bridge_geometry(
    path: List[Tuple[int, int]],
    path_info: Dict[str, np.ndarray],
    energy: np.ndarray,
    orientation: str,
) -> List[Tuple[int, int]]:
    n = len(path)
    if n == 0:
        return path
    high_flags = path_info.get("high_flags", np.zeros(n, dtype=bool))
    keep_flags = path_info.get("keep_flags", np.zeros(n, dtype=bool))
    runs = find_true_runs(high_flags, min_len=3)
    if len(runs) <= 1:
        return path

    new_path = [tuple(p) for p in path]
    h, w = energy.shape[:2]
    for r1, r2 in zip(runs[:-1], runs[1:]):
        a1, a2 = r1
        b1, b2 = r2
        gap_start = a2 + 1
        gap_end = b1 - 1
        if gap_end < gap_start:
            continue
        if not np.any(keep_flags[gap_start:gap_end + 1]):
            continue
        x0, y0 = path[a2]
        x1, y1 = path[b1]
        gap_len = gap_end - gap_start + 1
        for j, idx in enumerate(range(gap_start, gap_end + 1), start=1):
            t = j / float(gap_len + 1)
            if orientation == "horizontal":
                x_old, _ = path[idx]
                y_new = int(round((1.0 - t) * y0 + t * y1))
                y_new = max(0, min(h - 1, y_new))
                new_path[idx] = (int(x_old), int(y_new))
            else:
                _, y_old = path[idx]
                x_new = int(round((1.0 - t) * x0 + t * x1))
                x_new = max(0, min(w - 1, x_new))
                new_path[idx] = (int(x_new), int(y_old))

    if orientation == "horizontal":
        xs = np.array([p[0] for p in new_path], dtype=np.int32)
        ys = np.array([p[1] for p in new_path], dtype=np.float32)
        kept = np.where(keep_flags)[0]
        if len(kept) >= 5:
            s, e = int(kept[0]), int(kept[-1])
            ys[s:e + 1] = smooth_1d(ys[s:e + 1], k=9)
        ys = np.clip(np.round(ys).astype(np.int32), 0, h - 1)
        return [(int(xs[i]), int(ys[i])) for i in range(n)]

    xs = np.array([p[0] for p in new_path], dtype=np.float32)
    ys = np.array([p[1] for p in new_path], dtype=np.int32)
    kept = np.where(keep_flags)[0]
    if len(kept) >= 5:
        s, e = int(kept[0]), int(kept[-1])
        xs[s:e + 1] = smooth_1d(xs[s:e + 1], k=9)
    xs = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    return [(int(xs[i]), int(ys[i])) for i in range(n)]



# ----------------------------
# Public datasets: orientation from the longer box side
# ----------------------------

def public_orientation(roi_width: int, roi_height: int) -> str:
    return "horizontal" if roi_width >= roi_height else "vertical"
