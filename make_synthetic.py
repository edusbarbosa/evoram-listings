"""Generate a SYNTHETIC listings dataset (planted word effects) so the
pipeline can be run and tested without any real marketplace data.

    python make_synthetic.py --n 1500 --out data/synthetic

The score is driven by (i) tabular covariates and (ii) a few planted words in
title/description; the RAM-GA should recover part of (ii).
"""

import argparse
import json
from pathlib import Path

import numpy as np

GOOD = ["original", "garantia", "premium", "kit", "lacrado", "oficial"]
BAD = ["generico", "usado", "similar", "replica", "avariado"]
FILLER = (
    "produto qualidade entrega rapida resistente leve moderno confortavel "
    "casa cozinha beleza cuidado pele cabelo roupa brinquedo ferramenta "
    "durável tamanho cor material uso diario presente ideal novo"
).split()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--shops", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    shop_quality = rng.normal(0, 0.4, a.shops)
    listings, scores = [], []
    for _ in range(a.n):
        s = int(rng.integers(0, a.shops))
        price = float(np.exp(rng.normal(3.8, 0.7)))
        discount = float(
            rng.choice([0, 5, 10, 20, 30, 50], p=[0.3, 0.15, 0.2, 0.15, 0.1, 0.1])
        )
        n_img = int(rng.integers(1, 10))
        n_attr = int(rng.integers(0, 12))
        brand = "Acme" if rng.random() < 0.4 else "None"
        good = [w for w in GOOD if rng.random() < 0.25]
        bad = [w for w in BAD if rng.random() < 0.2]
        t_words = list(rng.choice(FILLER, 5)) + good[:2] + bad[:1]
        d_words = list(rng.choice(FILLER, 30)) + good + bad
        rng.shuffle(t_words)
        rng.shuffle(d_words)
        # a synergy: "kit" + "garantia" together help more than separately
        syn = 0.5 if ("kit" in good and "garantia" in good) else 0.0
        latent = (
            0.25 * np.log(price)
            + 0.01 * discount
            + 0.06 * n_img
            + 0.03 * n_attr
            + 0.3 * (brand != "None")
            + 0.45 * len(good)
            - 0.5 * len(bad)
            + syn
            + shop_quality[s]
            + rng.normal(0, 1.0)
        )
        scores.append({"score": float(1 / (1 + np.exp(-(latent - 2.2))))})
        listings.append(
            {
                "Product Name": " ".join(t_words).capitalize(),
                "Description": " ".join(d_words),
                "Shop Name": f"shop_{s:03d}",
                "Price": f"R$ {price:.2f}",
                "Price Min": f"{price*0.9:.2f}",
                "Price Max": f"{price*1.1:.2f}",
                "Discount": f"{discount:.0f}%",
                "All Images": "||".join(f"img{k}.jpg" for k in range(n_img)),
                "Attributes": ",".join(f"a{k}" for k in range(n_attr)) or "None",
                "Brand": brand,
            }
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "listings.json").write_text(
        json.dumps(listings, ensure_ascii=False), encoding="utf-8"
    )
    (out / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    print(f"Wrote {a.n} synthetic listings to {out}/")


if __name__ == "__main__":
    main()
