import cv2
import numpy as np

def adaptive_tube_to_logits(roi, box, image_shape, sz, scale):
    """Place the tube on a full-image canvas and convert it to signed mask logits (Eq. 7)."""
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
