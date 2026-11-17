from typing import Dict, Tuple
import cv2
import numpy as np
from .energy import normalize_to_u8, intensity_energy_crack_fused, intensity_energy_sealed_fused, range_energy_fused

HORIZONTAL_CLASSES = {0, 2}
VERTICAL_CLASSES = {3, 4, 5}
SEALED_CLASSES = {2, 5}

def get_orientation(cls_id: int, roi_w: int, roi_h: int) -> str:
    if cls_id in HORIZONTAL_CLASSES:
        return "horizontal"
    if cls_id in VERTICAL_CLASSES:
        return "vertical"
    return "horizontal" if roi_w >= roi_h else "vertical"

def ridge_map_fused(e_u8: np.ndarray, ori: str, frac: float) -> np.ndarray:
    e = e_u8.astype(np.float32) / 255.0
    h, w = e.shape
    if ori == "vertical":
        k = max(7, int(round(w * frac)))
        if k % 2 == 0:
            k += 1
        mean = cv2.blur(e, (k, 1), borderType=cv2.BORDER_REPLICATE)
        mx = cv2.dilate(e, np.ones((1, k), np.uint8), iterations=1)
    else:
        k = max(7, int(round(h * frac)))
        if k % 2 == 0:
            k += 1
        mean = cv2.blur(e, (1, k), borderType=cv2.BORDER_REPLICATE)
        mx = cv2.dilate(e, np.ones((k, 1), np.uint8), iterations=1)

    contrast = np.clip(e - mean, 0, None)
    peakness = np.clip(e / (mx + 1e-6), 0, 1) * e
    return normalize_to_u8(0.75 * (normalize_to_u8(contrast).astype(np.float32) / 255.0) + 0.25 * peakness)



def fused_heatmaps_for_bbox(
    intensity_roi_bgr: np.ndarray,
    range_roi_bgr: np.ndarray,
    cls_id: int,
    args,
) -> Tuple[Dict[str, np.ndarray], str]:
    """Compute selected E_I, E_R, and Fuse2 for one bbox ROI."""
    intensity_gray = cv2.cvtColor(intensity_roi_bgr, cv2.COLOR_BGR2GRAY)
    range_gray = cv2.cvtColor(range_roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_h, roi_w = intensity_gray.shape[:2]
    orientation = get_orientation(cls_id, roi_w, roi_h)

    if cls_id in SEALED_CLASSES:
        energy_i = intensity_energy_sealed_fused(
            intensity_gray,
            orientation,
            args,
        )
    else:
        energy_i = intensity_energy_crack_fused(
            intensity_gray,
            orientation,
            args,
        )

    energy_r = range_energy_fused(range_gray, orientation, args)

    intensity_float = energy_i.astype(np.float32) / 255.0
    range_float = energy_r.astype(np.float32) / 255.0
    agreement = np.minimum(intensity_float, range_float)

    ridge_i = ridge_map_fused(
        energy_i,
        orientation,
        args.ridge_window_frac,
    ).astype(np.float32) / 255.0
    ridge_r = ridge_map_fused(
        energy_r,
        orientation,
        args.ridge_window_frac,
    ).astype(np.float32) / 255.0
    ridge_union = np.maximum(ridge_i, ridge_r)

    fuse2 = (
        0.45 * intensity_float
        + 0.35 * range_float
        + 0.25 * agreement
        + 0.40 * ridge_union
    )

    return {
        "E_I": energy_i,
        "E_R": energy_r,
        "Fuse2": normalize_to_u8(fuse2),
    }, orientation




def public_heatmaps(intensity_roi_bgr, range_roi_bgr, args):
    from .geometry import public_orientation

    intensity_gray = cv2.cvtColor(intensity_roi_bgr, cv2.COLOR_BGR2GRAY)
    range_gray = cv2.cvtColor(range_roi_bgr, cv2.COLOR_BGR2GRAY)

    h, w = intensity_gray.shape[:2]
    orientation = public_orientation(w, h)

    energy_i = intensity_energy_crack_fused(intensity_gray, orientation, args)
    energy_r = range_energy_fused(range_gray, orientation, args)

    intensity_float = energy_i.astype(np.float32) / 255.0
    range_float = energy_r.astype(np.float32) / 255.0
    agreement = np.minimum(intensity_float, range_float)

    ridge_i = ridge_map_fused(energy_i, orientation, args.ridge_window_frac).astype(np.float32) / 255.0
    ridge_r = ridge_map_fused(energy_r, orientation, args.ridge_window_frac).astype(np.float32) / 255.0
    ridge_union = np.maximum(ridge_i, ridge_r)

    fuse2 = (
        0.45 * intensity_float
        + 0.35 * range_float
        + 0.25 * agreement
        + 0.40 * ridge_union
    )

    return {
        "E_I": energy_i,
        "E_R": energy_r,
        "Fuse2": normalize_to_u8(fuse2),
    }, orientation
