import cv2
import numpy as np

def percentile_normalize(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32)
    p1 = np.percentile(gray, 1)
    p99 = np.percentile(gray, 99)
    if p99 <= p1:
        return np.zeros_like(gray, dtype=np.uint8)
    out = (gray - p1) / (p99 - p1)
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8)


def normalize_to_u8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.uint8)
    out = (arr - mn) / (mx - mn)
    return (out * 255).astype(np.uint8)


def two_side_dark_fused(blur: np.ndarray, ori: str, off_frac: float, wid_frac: float) -> np.ndarray:
    g = blur.astype(np.float32)
    h, w = g.shape
    if ori == "vertical":
        off = max(4, int(round(w * off_frac)))
        wid = max(3, int(round(w * wid_frac)))
        wid = min(wid, max(3, w // 4))
        if wid % 2 == 0:
            wid += 1
        lm = cv2.blur(g, (wid, 1), borderType=cv2.BORDER_REPLICATE)
        xs = np.arange(w)
        left = lm[:, np.clip(xs - off, 0, w - 1)]
        right = lm[:, np.clip(xs + off, 0, w - 1)]
        center = cv2.GaussianBlur(g, (3, 5), 0)
        r = np.minimum(left - center, right - center)
    else:
        off = max(4, int(round(h * off_frac)))
        wid = max(3, int(round(h * wid_frac)))
        wid = min(wid, max(3, h // 4))
        if wid % 2 == 0:
            wid += 1
        lm = cv2.blur(g, (1, wid), borderType=cv2.BORDER_REPLICATE)
        ys = np.arange(h)
        up = lm[np.clip(ys - off, 0, h - 1), :]
        down = lm[np.clip(ys + off, 0, h - 1), :]
        center = cv2.GaussianBlur(g, (5, 3), 0)
        r = np.minimum(up - center, down - center)
    return np.clip(r, 0, None)


def two_side_contrast_fused(blur: np.ndarray, ori: str, off_frac: float, wid_frac: float) -> np.ndarray:
    g = blur.astype(np.float32)
    h, w = g.shape
    if ori == "vertical":
        off = max(4, int(round(w * off_frac)))
        wid = max(3, int(round(w * wid_frac)))
        wid = min(wid, max(3, w // 4))
        if wid % 2 == 0:
            wid += 1
        lm = cv2.blur(g, (wid, 1), borderType=cv2.BORDER_REPLICATE)
        xs = np.arange(w)
        left = lm[:, np.clip(xs - off, 0, w - 1)]
        right = lm[:, np.clip(xs + off, 0, w - 1)]
        center = cv2.GaussianBlur(g, (3, 5), 0)
        r = np.minimum(np.abs(center - left), np.abs(center - right))
    else:
        off = max(4, int(round(h * off_frac)))
        wid = max(3, int(round(h * wid_frac)))
        wid = min(wid, max(3, h // 4))
        if wid % 2 == 0:
            wid += 1
        lm = cv2.blur(g, (1, wid), borderType=cv2.BORDER_REPLICATE)
        ys = np.arange(h)
        up = lm[np.clip(ys - off, 0, h - 1), :]
        down = lm[np.clip(ys + off, 0, h - 1), :]
        center = cv2.GaussianBlur(g, (5, 3), 0)
        r = np.minimum(np.abs(center - up), np.abs(center - down))
    return np.clip(r, 0, None)


def intensity_energy_crack_fused(gray: np.ndarray, ori: str, args) -> np.ndarray:
    g0 = percentile_normalize(gray)
    blur = cv2.GaussianBlur(g0, (3, 3), 0)
    h, w = blur.shape
    g = blur.astype(np.float32)

    if ori == "vertical":
        k = max(9, min(41, int(round(w * 0.13)) | 1))
        kernels = [(9, 3), (15, 3), (25, 5), (k, 3)]
    else:
        k = max(9, min(41, int(round(h * 0.13)) | 1))
        kernels = [(3, 9), (3, 15), (5, 25), (3, k)]

    valley = np.zeros_like(g)
    dbh = np.zeros_like(g)
    for kw, kh in kernels:
        bg = cv2.blur(g, (kw, kh))
        valley = np.maximum(valley, np.clip(bg - g, 0, None))
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        closed = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, ker)
        dbh = np.maximum(dbh, cv2.subtract(closed, blur).astype(np.float32))

    ts = normalize_to_u8(two_side_dark_fused(blur, ori, args.flank_offset_frac, args.flank_width_frac))
    valley_u8 = normalize_to_u8(valley)
    dbh_u8 = normalize_to_u8(dbh)
    inv_dark = normalize_to_u8(255 - blur)

    sigma = max(9.0, 0.10 * max(h, w))
    broad = cv2.GaussianBlur(blur.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    broad_dark = normalize_to_u8(255 - broad)
    gate = np.clip((190.0 - blur.astype(np.float32)) / 100.0, 0.20, 1.00)

    e = (
        args.twoside_weight * ts.astype(np.float32)
        + 0.55 * args.blackhat_weight * dbh_u8.astype(np.float32)
        + 0.30 * args.valley_weight * valley_u8.astype(np.float32)
        + args.invdark_weight * inv_dark.astype(np.float32)
    )
    e = e * gate - args.broad_dark_penalty * broad_dark.astype(np.float32)
    return normalize_to_u8(np.clip(e, 0, None))


def intensity_energy_sealed_fused(gray: np.ndarray, ori: str, args) -> np.ndarray:
    g0 = percentile_normalize(gray)
    blur = cv2.GaussianBlur(g0, (3, 3), 0)
    h, w = blur.shape

    absolute_dark = normalize_to_u8(255 - blur).astype(np.float32)
    cross_band = normalize_to_u8(two_side_dark_fused(blur, ori, args.flank_offset_frac, args.flank_width_frac)).astype(np.float32)

    inv = (255 - blur).astype(np.float32)
    if ori == "vertical":
        k = max(9, min(61, int(round(h * 0.18)) | 1))
        continuity = cv2.blur(inv, (1, k), borderType=cv2.BORDER_REPLICATE)
    else:
        k = max(9, min(61, int(round(w * 0.18)) | 1))
        continuity = cv2.blur(inv, (k, 1), borderType=cv2.BORDER_REPLICATE)
    continuity_u8 = normalize_to_u8(continuity).astype(np.float32)

    e = (
        args.sealed_absdark_weight * absolute_dark
        + args.sealed_crossband_weight * cross_band
        + args.sealed_continuity_weight * continuity_u8
    )
    gate = np.clip((215.0 - blur.astype(np.float32)) / 110.0, 0.35, 1.00)
    e = e * gate
    return normalize_to_u8(np.clip(e, 0, None))


def range_energy_fused(gray: np.ndarray, ori: str, args) -> np.ndarray:
    g0 = percentile_normalize(gray)
    blur = cv2.GaussianBlur(g0, (3, 3), 0)
    g = blur.astype(np.float32)
    h, w = blur.shape

    if ori == "vertical":
        grad = np.abs(cv2.Scharr(g, cv2.CV_32F, 1, 0))
        ksize = (max(9, min(31, (w // 6) * 2 + 1)), 3)
    else:
        grad = np.abs(cv2.Scharr(g, cv2.CV_32F, 0, 1))
        ksize = (3, max(9, min(31, (h // 6) * 2 + 1)))

    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    residual = np.abs(g - cv2.blur(g, ksize))
    ts = two_side_contrast_fused(blur, ori, args.flank_offset_frac, args.flank_width_frac)

    e = (
        args.range_twoside_weight * normalize_to_u8(ts).astype(np.float32)
        + args.range_grad_weight * normalize_to_u8(grad).astype(np.float32)
        + args.range_laplacian_weight * normalize_to_u8(lap).astype(np.float32)
        + args.range_residual_weight * normalize_to_u8(residual).astype(np.float32)
    )
    e = cv2.GaussianBlur(e.astype(np.float32), (3, 3), 0)
    return normalize_to_u8(e)
