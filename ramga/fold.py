"""One outer fold: tabular Ridge -> RAM(title) -> RAM(description) cascade.

Each RAM is evolved by the GA on the *residual* left by the previous stage
(coordinate boosting), always scored on inner out-of-fold predictions.
"""

from typing import Any, Dict, List

import numpy as np
from sklearn.preprocessing import StandardScaler

from .combiners import (
    cascade_factory,
    fit_coordinate_ram_stage,
    out_of_fold_predictions,
    predict_with_correction,
    ridge_factory,
)
from .config import Config
from .data import purge_training, purged_group_partitions
from .ga import fit_random_subnet, fit_ram_subnet
from .ram import (
    RAMNetwork,
    apply_standardization,
    fit_standardization,
    fit_text_vectorizer,
)
from .target import transform_target

M_BASE = "Tabular Ridge (baseline)"
M_RAND = "Tab + RAM random wiring (title+desc)"
M_TITLE = "Tab + RAM-GA (title)"
M_FULL = "Tab + RAM-GA (title+desc)"
MODELS = (M_BASE, M_RAND, M_TITLE, M_FULL)
CONTRASTS = (
    ("RAM-GA (title+desc) over tabular baseline", M_FULL, M_BASE),
    ("RAM-GA (title) over tabular baseline", M_TITLE, M_BASE),
    ("Evolved wiring over random wiring", M_FULL, M_RAND),
    ("Random wiring over tabular baseline", M_RAND, M_BASE),
)


def _cascade(networks, names, xs_tr, xs_te, residual0, inner_folds, cfg, seed, mode):
    """Run the stagewise RAM cascade; return OOF/test signals and info."""
    cp = cfg.ram_ga
    alpha_ram = float(cfg.combiners.alpha_ridge_ram)
    n_r = len(networks)
    s_oof = np.zeros((len(residual0), n_r))
    s_te = np.zeros((len(xs_te[0]), n_r))
    residual = residual0.copy()
    info, histories = [], {}
    for j, (net, name, xa, xb) in enumerate(zip(networks, names, xs_tr, xs_te)):
        if mode == "ga":
            fit = fit_ram_subnet(
                net,
                name,
                xa,
                residual,
                inner_folds,
                cp,
                alpha_ram,
                seed + 101 * (j + 1),
                xb,
            )
        else:
            fit = fit_random_subnet(
                net, xa, residual, inner_folds, cp, alpha_ram, seed + 101 * (j + 1), xb
            )
        s_oof[:, j], s_te[:, j] = fit.oof_output, fit.test_output
        _, _, residual = fit_coordinate_ram_stage(fit.oof_output, residual, alpha_ram)
        histories[name] = fit.fitness_history
        info.append(
            {
                "name": name,
                "n_words": len(net.vocabulary),
                "n_ram_nodes": int(net.n_ram),
                "n_elites": int(fit.n_elites),
                "mean_jaccard": fit.mean_jaccard,
                "leader_fit": float(fit.fitness[0]),
                "fit_kth": float(fit.fitness[-1]),
                "nodes": [
                    (
                        list(net.vocabulary[fit.leader_indices[r]]),
                        np.round(fit.leader_table[r], 4).tolist(),
                    )
                    for r in range(net.n_ram)
                ],
            }
        )
    return s_oof, s_te, info, histories


def run_fold(
    data: Dict[str, Any], raw_tr: np.ndarray, te: np.ndarray, seed: int, cfg: Config
) -> Dict[str, Any]:
    prot, comb = cfg.protocol, cfg.combiners
    tr = purge_training(raw_tr, te, data["titles_norm"], data["descs_norm"], prot)

    y_tr = data["y"][tr]
    y_sqrt = transform_target(y_tr)
    y_min, y_max = float(y_tr.min()), float(y_tr.max())

    a8 = data["tabular"]
    scaler = StandardScaler().fit(a8[tr])
    z_tr, z_te = scaler.transform(a8[tr]), scaler.transform(a8[te])

    networks: List[RAMNetwork] = []
    names, xs_tr, xs_te = [], [], []
    for label, texts in (
        ("TITLE", data["titles"]),
        ("DESCRIPTION", data["descriptions"]),
    ):
        xa, xb, vocab = fit_text_vectorizer(texts, tr, cfg.text, te)
        networks.append(RAMNetwork(vocab, len(tr), cfg.ram_ga))
        names.append(label)
        xs_tr.append(xa)
        xs_te.append(xb)

    inner = purged_group_partitions(
        data["groups"][tr],
        data["titles_norm"][tr],
        data["descs_norm"][tr],
        int(prot.k_inner),
        seed,
        prot,
    )

    ridge = ridge_factory(comb.alpha_ridge_tab)
    residual0 = y_sqrt - out_of_fold_predictions(ridge, z_tr, y_sqrt, inner)

    s_oof, s_te, info, hist = _cascade(
        networks, names, xs_tr, xs_te, residual0, inner, cfg, seed, "ga"
    )
    r_oof, r_te, info_rand, _ = _cascade(
        networks, names, xs_tr, xs_te, residual0, inner, cfg, seed + 7, "random"
    )

    def stack(s_a, s_b, n):
        pat = fit_standardization(s_a[:, :n])
        return (
            np.column_stack([apply_standardization(s_a[:, :n], *pat), z_tr]),
            np.column_stack([apply_standardization(s_b[:, :n], *pat), z_te]),
        )

    def run(z_a, z_b, fn):
        return predict_with_correction(
            fn, z_a, y_sqrt, y_tr, z_b, inner, y_min, y_max, comb.affine_calibration_tau
        )

    def casc(n):
        return cascade_factory(
            n, comb.alpha_ridge_tab, comb.alpha_ridge_ram, comb.discount_factor
        )

    preds = {M_BASE: run(z_tr, z_te, ridge)}
    ga2 = stack(s_oof, s_te, 2)
    ga1 = stack(s_oof, s_te, 1)
    rd2 = stack(r_oof, r_te, 2)
    preds[M_FULL] = run(*ga2, casc(2))
    preds[M_TITLE] = run(*ga1, casc(1))
    preds[M_RAND] = run(*rd2, casc(2))

    return {
        "predictions": preds,
        "base": float(y_tr.mean()),
        "info": {
            "n_raw_train": int(len(raw_tr)),
            "n_purged_train": int(len(tr)),
            "networks": info,
            "networks_random": info_rand,
            "fitness_histories": hist,
        },
    }
