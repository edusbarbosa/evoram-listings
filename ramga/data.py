"""Data loading, tabular features, shop grouping and purging of clones.

Input format (JSON lists, same order):
  listings.json : [{"Product Name", "Description", "Shop Name", "Price",
                    "Price Min", "Price Max", "Discount", "All Images",
                    "Attributes", "Brand"}, ...]
  scores.json   : [{"score": float in [0, 1]}, ...]
"""

import json
import re
import unicodedata
from typing import Any, Dict, List, Tuple

import numpy as np

from .config import Config, Protocol

TABULAR_NAMES = (
    "log_price", "discount", "price_range", "n_images",
    "n_attributes", "has_brand", "title_len", "log_desc_len",
)


def _number(value: Any) -> float:
    m = re.search(r"\d+(?:[.,]\d+)?", str(value))
    return float(m.group(0).replace(",", ".")) if m else 0.0


def text_key(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).lower().split())


def extract_tabular_features(listings: List[Dict[str, Any]]) -> np.ndarray:
    rows = []
    for a in listings:
        price = max(_number(a.get("Price")), 0.0)
        pmin = max(_number(a.get("Price Min")), 0.01)
        pmax = max(_number(a.get("Price Max")), pmin)
        discount = min(max(_number(a.get("Discount")) / 100.0, 0.0), 1.0)
        imgs = str(a.get("All Images") or "").strip()
        n_imgs = (imgs.count("||") + 1) if imgs and imgs != "None" else 0
        attrs = str(a.get("Attributes") or "").strip()
        n_attrs = (attrs.count(",") + 1) if attrs and attrs != "None" else 0
        brand = str(a.get("Brand") or "").strip()
        has_brand = 0.0 if brand in ("", "None", "Not Available", "null") else 1.0
        title = str(a.get("Product Name") or "").strip()
        desc = str(a.get("Description") or "").strip()
        rows.append([
            np.log1p(price), discount, np.log1p(pmax / pmin), float(n_imgs),
            float(n_attrs), has_brand, float(len(title)), np.log1p(len(desc)),
        ])
    return np.array(rows, dtype=float)


def load_data(cfg: Config) -> Dict[str, Any]:
    with open(cfg.files.listings, encoding="utf-8") as f:
        listings = json.load(f)
    with open(cfg.files.scores, encoding="utf-8") as f:
        y = np.array([item["score"] for item in json.load(f)], dtype=float)
    if len(listings) != len(y):
        raise ValueError(f"{len(listings)} listings, but {len(y)} scores.")

    def text(a: Dict[str, Any], key: str) -> str:
        return unicodedata.normalize("NFC", str(a.get(key) or "").strip())

    prefix = int(cfg.protocol.clone_desc_prefix_len)
    shops_norm = [text_key(a.get("Shop Name")) or f"anon_{i}" for i, a in enumerate(listings)]
    return {
        "titles": np.array([text(a, "Product Name") for a in listings], dtype=object),
        "descriptions": np.array([text(a, "Description") for a in listings], dtype=object),
        "tabular": extract_tabular_features(listings),
        "y": y,
        "groups": np.unique(shops_norm, return_inverse=True)[1],
        "titles_norm": np.array([text_key(a.get("Product Name")) for a in listings], dtype=object),
        "descs_norm": np.array([text_key(a.get("Description"))[:prefix] for a in listings], dtype=object),
    }


def group_partitions(groups: np.ndarray, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Balanced K-fold in which every shop lives in exactly one fold."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    load = np.zeros(k, dtype=int)
    group_fold = np.empty(len(ids), dtype=int)
    for g in rng.permutation(len(ids)):
        least = np.flatnonzero(load == load.min())
        f = int(rng.choice(least))
        group_fold[g] = f
        load[f] += sizes[g]
    fold_idx = group_fold[inv]
    return [(np.flatnonzero(fold_idx != f), np.flatnonzero(fold_idx == f)) for f in range(k)]


def purge_training(tr, te, titles_norm, descs_norm, prot: Protocol) -> np.ndarray:
    """Drop training rows whose title/description duplicates a test row."""
    t_te = set(titles_norm[te]) - {""}
    d_te = set(descs_norm[te]) - {""}
    mask = np.array(
        [(titles_norm[i] not in t_te) and (descs_norm[i] not in d_te) for i in tr], dtype=bool
    )
    min_req = max(int(prot.min_samples_after_purge), int(len(tr) * float(prot.min_fraction_after_purge)))
    return tr if mask.sum() < min_req else tr[mask]


def purged_group_partitions(groups, titles_norm, descs_norm, k, seed, prot: Protocol):
    return [
        (purge_training(a, b, titles_norm, descs_norm, prot), b)
        for a, b in group_partitions(groups, k, seed)
    ]
