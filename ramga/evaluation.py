"""Metrics, repeated grouped CV and shop-level cluster bootstrap."""

import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata

from .config import Config
from .data import group_partitions
from .fold import CONTRASTS, MODELS, run_fold


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def metrics(y, pred, reference) -> Dict[str, float]:
    err = y - pred
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": float(1 - np.sum(err**2) / np.sum((y - reference) ** 2)),
        "Spearman": spearman(pred, y),
    }


def evaluate(data: Dict[str, Any], cfg: Config) -> Dict[str, Any]:
    prot = cfg.protocol
    n_rep, k, seed0 = int(prot.n_repetitions), int(prot.k_outer), int(prot.base_seed)
    y, groups = data["y"], data["groups"]
    n = len(y)
    tasks = []
    for rep in range(n_rep):
        for f, (tr, te) in enumerate(group_partitions(groups, k, seed0 + rep)):
            assert not set(groups[tr]) & set(groups[te]), "shop in both train and test"
            tasks.append((rep, tr, te, seed0 + 1000 * rep + f))
    cache = Path(prot.cache_dir) if prot.cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def cached_fold(rep, f, tr, te, s):
        path = cache / f"rep{rep}_seed{s}.pkl" if cache else None
        if path is not None and path.exists():
            return pickle.loads(path.read_bytes())
        out = run_fold(data, tr, te, s, cfg)
        if path is not None:
            path.write_bytes(pickle.dumps(out))
        return out

    outs = Parallel(n_jobs=int(prot.n_jobs), verbose=5)(
        delayed(cached_fold)(rep, i, tr, te, s)
        for i, (rep, tr, te, s) in enumerate(tasks)
    )

    preds = [{m: np.full(n, np.nan) for m in MODELS} for _ in range(n_rep)]
    base = [np.full(n, np.nan) for _ in range(n_rep)]
    for (rep, _, te, _), o in zip(tasks, outs):
        for m in MODELS:
            preds[rep][m][te] = o["predictions"][m]
        base[rep][te] = o["base"]
    return {
        "predictions": preds,
        "base": base,
        "info": outs[-1]["info"],
        "all_networks": [o["info"]["networks"] for o in outs],
        "fitness_histories": [o["info"]["fitness_histories"] for o in outs],
    }


def summarize(y, result) -> Dict[str, Dict[str, List[float]]]:
    out: Dict[str, Dict[str, List[float]]] = {m: {} for m in MODELS}
    for rep in range(len(result["base"])):
        base = result["base"][rep]
        for m in MODELS:
            for name, v in metrics(y, result["predictions"][rep][m], base).items():
                out[m].setdefault(name, []).append(v)
    return out


def cluster_bootstrap(y, groups, result, n_boot: int, seed: int):
    """Resample whole shops (the unit of dependence) with replacement."""
    n_rep = len(result["base"])
    _, inv = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    samples = {m: np.empty((n_boot, 2)) for m in MODELS}
    for b in range(n_boot):
        draw = rng.integers(0, len(rows), len(rows))
        ii = np.concatenate([rows[g] for g in draw])
        yb = y[ii]
        ry = rankdata(yb)
        ry = ry - ry.mean()
        for m in MODELS:
            r2, sp = [], []
            for rep in range(n_rep):
                p, ref = result["predictions"][rep][m][ii], result["base"][rep][ii]
                r2.append(1 - np.sum((yb - p) ** 2) / np.sum((yb - ref) ** 2))
                rp = rankdata(p)
                rp = rp - rp.mean()
                den = np.sqrt((rp**2).sum() * (ry**2).sum())
                sp.append((rp * ry).sum() / den if den > 0 else np.nan)
            samples[m][b] = (np.mean(r2), np.nanmean(sp))
    return samples


def model_intervals(summary, samples) -> Dict[str, Any]:
    out = {}
    for m in MODELS:
        item = {}
        for k, name in enumerate(("R2", "Spearman")):
            lo, hi = np.nanpercentile(samples[m][:, k], [2.5, 97.5])
            item[name] = {
                "mean": float(np.mean(summary[m][name])),
                "ci95": [float(lo), float(hi)],
                "prob_positive": float(np.mean(samples[m][:, k] > 0)),
            }
        out[m] = item
    return out


def paired_contrasts(summary, samples) -> List[Dict[str, Any]]:
    out = []
    for label, a, b in CONTRASTS:
        item: Dict[str, Any] = {"contrast": label, "A": a, "B": b}
        for k, name in enumerate(("R2", "Spearman")):
            per_rep = np.array(summary[a][name]) - np.array(summary[b][name])
            dif = samples[a][:, k] - samples[b][:, k]
            lo, hi = np.nanpercentile(dif, [2.5, 97.5])
            item[name] = {
                "delta": float(per_rep.mean()),
                "sd_across_repetitions": float(per_rep.std()),
                "ci95": [float(lo), float(hi)],
                "prob_delta_positive": float(np.mean(dif > 0)),
            }
        out.append(item)
    return out


def word_selection_frequency(all_networks, top: int = 15) -> Dict[str, Any]:
    """How often each word is wired into a leader node across all folds.

    A word chosen in many independent folds (different training shops, different
    GA seeds) is evidence that the evolved wiring is stable, not an artifact of
    one split."""
    from collections import Counter

    n_folds = len(all_networks)
    out: Dict[str, Any] = {"n_folds": n_folds}
    for k in range(len(all_networks[0])):
        name = all_networks[0][k]["name"]
        counts: Counter = Counter()
        for nets in all_networks:
            seen = {w for words, _ in nets[k]["nodes"] for w in words}
            counts.update(seen)
        out[name] = [
            (w, c, c / n_folds)
            for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        ]
    return out
