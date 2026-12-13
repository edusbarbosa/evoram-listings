"""Ridge base model and the orthogonal cascade of RAM signals."""

from typing import List, Tuple

import numpy as np
from sklearn.linear_model import Ridge

from .target import calibrate_oof_retransformation


def fit_orthogonal_cascade_weights(
    r_tr, initial_residual, alpha_ram: float
) -> np.ndarray:
    """Greedy non-negative stagewise weights, one per RAM signal."""
    n_networks = r_tr.shape[1]
    res = initial_residual - float(initial_residual.mean())
    bias = float(initial_residual.mean())
    weights = np.zeros(n_networks)
    for j in range(n_networks):
        col = r_tr[:, j]
        col_c = col - float(col.mean())
        denom = float(np.dot(col_c, col_c)) + float(alpha_ram)
        w = max(0.0, float(np.dot(col_c, res)) / denom)
        weights[j] = w
        bias -= w * float(col.mean())
        res = res - w * col_c
    return np.concatenate([[bias], weights])


def fit_coordinate_ram_stage(ram_oof, residual, alpha_ram: float):
    """Standardize one OOF RAM signal and remove its effect from the residual."""
    sd = float(ram_oof.std())
    if sd <= 1e-8:
        return np.zeros_like(ram_oof), 0.0, residual.copy()
    z = (ram_oof - float(ram_oof.mean())) / sd
    w = max(0.0, float(np.dot(z, residual)) / (len(residual) + float(alpha_ram)))
    return z, w, residual - w * z


def ridge_factory(alpha: float):
    def fn(z_tr, y_tr, z_te):
        return Ridge(alpha=float(alpha)).fit(z_tr, y_tr).predict(z_te)

    return fn


def cascade_factory(n_ram: int, alpha_tab: float, alpha_ram: float, discount: float):
    """Predictor over z = [RAM signals | tabular]: Ridge(tabular) plus a
    discounted, non-negative linear correction from the RAM signals."""

    def fn(z_tr, y_tr, z_te):
        tab_tr, tab_te = z_tr[:, n_ram:], z_te[:, n_ram:]
        ridge = Ridge(alpha=float(alpha_tab)).fit(tab_tr, y_tr)
        res = y_tr - ridge.predict(tab_tr)
        w = fit_orthogonal_cascade_weights(z_tr[:, :n_ram], res, alpha_ram)
        return ridge.predict(tab_te) + discount * (w[0] + z_te[:, :n_ram] @ w[1:])

    return fn


def out_of_fold_predictions(predict_fn, features, target, folds) -> np.ndarray:
    pred = np.empty_like(target)
    for train, test in folds:
        pred[test] = predict_fn(features[train], target[train], features[test])
    return pred


def predict_with_correction(
    predict_fn, z_tr, y_sqrt, y_real_tr, z_te, folds, y_min, y_max, tau
) -> np.ndarray:
    pred_te = predict_fn(z_tr, y_sqrt, z_te)
    oof = np.empty_like(y_sqrt)
    for a, b in folds:
        oof[b] = predict_fn(z_tr[a], y_sqrt[a], z_tr[b])
    return calibrate_oof_retransformation(y_real_tr, oof, pred_te, y_min, y_max, tau)
