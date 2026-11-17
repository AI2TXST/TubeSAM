"""ACP annotation I/O: YOLO-format boxes, polygon masks, and per-class ground truth."""
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NAMES = {0: 'Transverse', 1: 'Joint', 2: 'Sealed_transverse', 3: 'Longitudinal', 4: 'Lane_longitudinal',
         5: 'Sealed_longitudinal', 6: 'Block', 7: 'Alligator', 8: 'Pothole'}


def read_boxes(path, w, h):
    """Read normalized ``cls cx cy w h`` boxes; returns ``[(cls, (x1, y1, x2, y2)), ...]`` in pixels."""
    result = []
    for ln, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        t = line.split()
        if not t:
            continue
        if len(t) != 5:
            raise ValueError(f'{path}:{ln} bbox expected 5 values')
        c = int(t[0])
        a = list(map(float, t[1:]))
        if c not in NAMES or not all(map(math.isfinite, a)):
            raise ValueError(f'{path}:{ln} bad bbox')
        xc, yc, bw, bh = a
        if min(a) < 0 or max(a) > 1.00001:
            raise ValueError(f'{path}:{ln} bbox expected normalized xywh')
        x1 = max(0, min(w - 1, (xc - bw / 2) * w))
        y1 = max(0, min(h - 1, (yc - bh / 2) * h))
        x2 = max(0, min(w - 1, (xc + bw / 2) * w))
        y2 = max(0, min(h - 1, (yc + bh / 2) * h))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'{path}:{ln} invalid bbox')
        result.append((c, (x1, y1, x2, y2)))
    return result


def read_polys(path, w, h):
    """Read normalized ``cls x1 y1 x2 y2 ...`` polygons; returns ``{cls: [int32 (N, 2) arrays]}``."""
    result = defaultdict(list)
    for ln, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        t = line.split()
        if not t:
            continue
        if len(t) < 7 or (len(t) - 1) % 2:
            raise ValueError(f'{path}:{ln} malformed polygon')
        c = int(t[0])
        vals = np.array(list(map(float, t[1:])), dtype=np.float64)
        if c not in NAMES or not np.isfinite(vals).all() or vals.min() < 0 or vals.max() > 1.00001:
            raise ValueError(f'{path}:{ln} invalid polygon')
        pts = vals.reshape(-1, 2)
        # rasterize on the original pixel grid; clip rather than wrap
        pts[:, 0] = np.clip(np.rint(pts[:, 0] * w), 0, w - 1)
        pts[:, 1] = np.clip(np.rint(pts[:, 1] * h), 0, h - 1)
        result[c].append(pts.astype(np.int32))
    return result


def gt_masks(polys, h, w):
    """Union of all polygons of each class as a boolean mask."""
    d = {}
    for c, contours in polys.items():
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, contours, 1)
        d[c] = m.astype(bool)
    return d
