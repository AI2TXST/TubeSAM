import cv2
import numpy as np

def tube_mask_to_low_res_logits(tube_mask01: np.ndarray, logit_scale: float = 6.0) -> np.ndarray:
    """Convert full-resolution binary tube mask into 1x256x256 soft logits."""
    m = tube_mask01.astype(np.float32)
    if m.max() > 1:
        m = m / 255.0
    small = cv2.resize(m, (256, 256), interpolation=cv2.INTER_LINEAR)
    small = np.clip(small, 0.0, 1.0)
    logits = (small * 2.0 - 1.0) * float(logit_scale)
    return logits.astype(np.float32)[None, :, :]


def adaptive_tube_to_logits(roi, box, image_shape, sz, scale):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = box

    full = np.zeros((h, w), dtype=np.float32)
    full[y1:y2 + 1, x1:x2 + 1] = roi

    small = cv2.resize(
        full, (sz[1], sz[0]),
        interpolation=cv2.INTER_LINEAR
    )
    logits = ((np.clip(small, 0, 1) * 2 - 1) * scale).astype(np.float32)[None]

    if not np.isfinite(logits).all():
        raise RuntimeError("NaN tube logits")

    return logits
