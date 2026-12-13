"""Build the public, anonymized dataset from a raw marketplace export.

Keeps only what the model reads: title, description, price fields, discount,
and the counts of images/attributes/brand presence. Shop names become opaque
IDs, image URLs and attribute strings are replaced by placeholders with the
same counts, and sales-related columns (rank, sold count, ratings, likes,
dates, URLs) are dropped.

    python prepare_data.py --raw dataset.json --scores dataset_fitness.json \
                           --out data/public
"""

import argparse
import json
from pathlib import Path

from ramga.data import extract_tabular_features, TABULAR_NAMES

KEEP = ("Product Name", "Description", "Price", "Price Min", "Price Max", "Discount")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default="data/public")
    a = ap.parse_args()

    raw = json.load(open(a.raw, encoding="utf-8"))
    scores = json.load(open(a.scores, encoding="utf-8"))
    assert len(raw) == len(scores)
    tab = extract_tabular_features(raw)
    i_img, i_att, i_brand = (
        TABULAR_NAMES.index(k) for k in ("n_images", "n_attributes", "has_brand")
    )

    shop_ids, out = {}, []
    for k, item in enumerate(raw):
        row = {key: item.get(key) for key in KEEP}
        shop = str(item.get("Shop Name"))
        row["Shop Name"] = shop_ids.setdefault(shop, f"shop_{len(shop_ids):04d}")
        n_img, n_att = int(tab[k, i_img]), int(tab[k, i_att])
        row["All Images"] = (
            " || ".join(f"img_{j}" for j in range(n_img)) if n_img else "None"
        )
        row["Attributes"] = (
            ", ".join(f"attr_{j}" for j in range(n_att)) if n_att else "None"
        )
        row["Brand"] = "brand" if tab[k, i_brand] else "None"
        out.append(row)

    # The anonymized file must reproduce exactly the same tabular features.
    import numpy as np

    assert np.allclose(extract_tabular_features(out), tab), "feature mismatch"

    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "listings.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8"
    )
    (d / "scores.json").write_text(
        json.dumps([{"score": s["score"]} for s in scores]), encoding="utf-8"
    )
    print(f"{len(out)} listings, {len(shop_ids)} shops -> {d}/")


if __name__ == "__main__":
    main()
