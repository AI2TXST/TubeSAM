import cv2
import numpy as np
from . import energy as tube

def crack500_energy_no_broad(
    roi_bgr: np.ndarray,
    orientation: str,
    tube,
    heat_args
):

    gray = cv2.cvtColor(
        roi_bgr,
        cv2.COLOR_BGR2GRAY
    )

    g0 = (
        tube.percentile_normalize(
            gray
        )
    )

    blur = cv2.GaussianBlur(
        g0,
        (3, 3),
        0
    )

    h, w = (
        blur.shape
    )

    g = blur.astype(
        np.float32
    )

    # --------------------------------------------------------
    # Same orientation-dependent kernels as ACP
    # --------------------------------------------------------

    if orientation == "vertical":

        k = max(
            9,
            min(
                41,
                int(
                    round(
                        w * 0.13
                    )
                ) | 1
            )
        )

        kernels = [
            (9, 3),
            (15, 3),
            (25, 5),
            (k, 3),
        ]

    else:

        k = max(
            9,
            min(
                41,
                int(
                    round(
                        h * 0.13
                    )
                ) | 1
            )
        )

        kernels = [
            (3, 9),
            (3, 15),
            (5, 25),
            (3, k),
        ]

    # --------------------------------------------------------
    # Same ACP valley / black-hat
    # --------------------------------------------------------

    valley = np.zeros_like(
        g
    )

    dbh = np.zeros_like(
        g
    )

    for kw, kh in kernels:

        bg = cv2.blur(
            g,
            (
                kw,
                kh
            )
        )

        valley = np.maximum(
            valley,
            np.clip(
                bg - g,
                0,
                None
            )
        )

        ker = (
            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (
                    kw,
                    kh
                )
            )
        )

        closed = cv2.morphologyEx(
            blur,
            cv2.MORPH_CLOSE,
            ker
        )

        dbh = np.maximum(
            dbh,
            cv2.subtract(
                closed,
                blur
            ).astype(
                np.float32
            )
        )

    # --------------------------------------------------------
    # Same ACP two-side response
    # --------------------------------------------------------

    ts = (
        tube.normalize_to_u8(
            tube.two_side_dark_fused(
                blur,
                orientation,
                heat_args.flank_offset_frac,
                heat_args.flank_width_frac
            )
        )
    )

    valley_u8 = (
        tube.normalize_to_u8(
            valley
        )
    )

    dbh_u8 = (
        tube.normalize_to_u8(
            dbh
        )
    )

    inv_dark = (
        tube.normalize_to_u8(
            255 - blur
        )
    )

    # --------------------------------------------------------
    # Same positive energy as ACP
    # --------------------------------------------------------

    positive_energy = (
        heat_args.twoside_weight
        * ts.astype(
            np.float32
        )

        + 0.55
        * heat_args.blackhat_weight
        * dbh_u8.astype(
            np.float32
        )

        + 0.30
        * heat_args.valley_weight
        * valley_u8.astype(
            np.float32
        )

        + heat_args.invdark_weight
        * inv_dark.astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # Same gate as ACP
    # --------------------------------------------------------

    gate = np.clip(
        (
            190.0
            - blur.astype(
                np.float32
            )
        )
        / 100.0,
        0.20,
        1.00
    )

    gated_positive = (
        positive_energy
        * gate
    )

    # --------------------------------------------------------
    # V2 CHANGE:
    #
    # NO broad-dark subtraction.
    #
    # We do not add broad-dark either.
    # It is simply neutral.
    # --------------------------------------------------------

    final_energy = (
        tube.normalize_to_u8(
            np.clip(
                gated_positive,
                0,
                None
            )
        )
    )

    return final_energy
