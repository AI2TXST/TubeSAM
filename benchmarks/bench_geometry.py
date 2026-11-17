"""Benchmark the exact fast geometry against the reference on synthetic crack energy maps.

    pip install -e ".[fast]"
    python benchmarks/bench_geometry.py            # 4 ROI sizes x both orientations
    python benchmarks/bench_geometry.py --reps 5

ROI sizes match the quartile medians of the ACP ablation subset (3.1k-114k cells).
Every fast result is checked against the reference before it is timed.
Reference numbers on the ACP data (Xeon W-2223, SAM3, RTX A5000) are in README.md.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tubesam import _fast, backbone, geometry, tube  # noqa: E402

SHAPES = [("vertical", 60, 52), ("vertical", 120, 90), ("horizontal", 150, 217), ("horizontal", 250, 456)]


def crack_energy(h, w, orientation, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(40, 12, (h, w))
    steps, n = (w, h) if orientation == "horizontal" else (h, w)
    c = n / 2.0
    for t in range(steps):
        c = float(np.clip(c + rng.normal(0, 0.8), 0, n - 1))
        for off, amp in ((0, 160), (-1, 70), (1, 70), (-2, 30), (2, 30)):
            j = int(round(c)) + off
            if 0 <= j < n:
                if orientation == "horizontal":
                    e[j, t] += amp
                else:
                    e[t, j] += amp
    return np.clip(e, 0, 255).astype(np.uint8)


def run_geometry(e, orientation, fast):
    t0 = time.perf_counter()
    path = backbone.dynamic_path_jump(e, orientation, fast=fast)
    t1 = time.perf_counter()
    path = backbone_post(path, e, orientation)
    t2 = time.perf_counter()
    out = tube.adaptive_width_from_energy(e, path, orientation, base_radius=1, fast=fast)
    t3 = time.perf_counter()
    return (path, out), (t1 - t0, t2 - t1, t3 - t2)


def backbone_post(path, e, orientation):
    # the post-DP steps of backbone.jump_fixed_path_from_energy
    path = geometry.smooth_path_geometry(path, e, orientation, k=17)
    info = geometry.bridge_low_confidence_gaps(path, e, orientation)
    info = geometry.force_continuous_backbone(path, info)
    path = geometry.stabilize_bridge_geometry(path, info, e, orientation)
    kept = np.where(info.get("keep_flags", np.ones(len(path), dtype=bool)))[0]
    if len(kept) >= 2:
        path = path[int(kept[0]):int(kept[-1]) + 1]
    return path


def timed(e, orientation, fast, reps):
    if not fast:
        os.environ["TUBESAM_REFERENCE"] = "1"
    try:
        best = None
        for _ in range(reps):
            res, t = run_geometry(e, orientation, fast)
            best = t if best is None else tuple(min(a, b) for a, b in zip(best, t))
    finally:
        os.environ.pop("TUBESAM_REFERENCE", None)
    return res, best


def same(a, b):
    (pa, (ma, la, ra, sa)), (pb, (mb, lb, rb, sb)) = a, b
    return pa == pb and np.array_equal(ma, mb) and np.array_equal(la, lb) and np.array_equal(ra, rb) and sa == sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    if not _fast.HAVE_NUMBA:
        print("numba not installed: the DP falls back to the reference (pip install -e \".[fast]\")")
    crack_energy(8, 8, "vertical")
    run_geometry(crack_energy(40, 40, "vertical"), "vertical", True)     # JIT warm-up

    print("times in ms (best of --reps); x = reference / fast")
    print(f"{'ROI':>18} {'cells':>7} | {'DP ref':>7} {'fast':>6} {'x':>5} | {'post ref':>8} {'fast':>6} {'x':>5}"
          f" | {'width ref':>9} {'fast':>6} {'x':>5} | identical")
    tot_r = tot_f = 0.0
    for ori, h, w in SHAPES:
        e = crack_energy(h, w, ori, seed=h * w)
        ref, tr = timed(e, ori, False, args.reps)
        new, tf = timed(e, ori, True, args.reps)
        ok = same(ref, new)
        tot_r += sum(tr); tot_f += sum(tf)
        cells = f"{h * w / 1000:.1f}k"
        print(f"{ori:>10} {h:3d}x{w:<3d} {cells:>7} | "
              + " | ".join(f"{a * 1e3:{wd}.1f} {b * 1e3:6.2f} {a / b:4.1f}x" for (a, b), wd in zip(zip(tr, tf), (7, 8, 9)))
              + f" | {'yes' if ok else 'NO'}")
        if not ok:
            raise SystemExit("MISMATCH between fast and reference geometry")
    print(f"total geometry: reference {tot_r * 1e3:.1f} ms, fast {tot_f * 1e3:.1f} ms ({tot_r / tot_f:.1f}x)")


if __name__ == "__main__":
    main()
