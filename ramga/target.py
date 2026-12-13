"""Target transformation: square root + out-of-fold affine calibration."""

import numpy as np


def transform_target(y: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(y, 0.0, 1.0))


def calibrate_oof_retransformation(
    y_real_tr: np.ndarray,
    oof_sqrt: np.ndarray,
    pred_te_sqrt: np.ndarray,
    y_min: float,
    y_max: float,
    tau: float,
) -> np.ndarray:
    """Back-transform from sqrt(y) to y, fitting a slope b in [0, 1] on the
    out-of-fold predictions (corrects Jensen's bias)."""
    p0_oof = np.square(np.maximum(oof_sqrt, 0.0))
    p0_te = np.square(np.maximum(pred_te_sqrt, 0.0))
    mean_y = float(np.mean(y_real_tr))
    mean_p0 = float(np.mean(p0_oof))
    p0_cent = p0_oof - mean_p0
    denom = float(np.dot(p0_cent, p0_cent)) + float(tau)
    numer = float(np.dot(y_real_tr - mean_y, p0_cent))
    b = float(np.clip(numer / denom, 0.0, 1.0))
    return np.clip(mean_y + b * (p0_te - mean_p0), y_min, y_max)
