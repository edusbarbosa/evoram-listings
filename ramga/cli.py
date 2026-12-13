"""Command line entry point.

python -m ramga --listings data/listings.json --scores data/scores.json
python -m ramga --repetitions 1 --bootstrap 200      # quick run
python -m ramga --placebo                            # leakage sanity check
python -m ramga --set ram_ga.n_generations=40
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import Config, to_dict
from .data import load_data
from .evaluation import (
    cluster_bootstrap,
    evaluate,
    model_intervals,
    paired_contrasts,
    summarize,
    word_selection_frequency,
)
from .report import plot_fitness_history, print_network, print_results, write_markdown


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--listings")
    ap.add_argument("--scores")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    ap.add_argument("--repetitions", type=int)
    ap.add_argument("--bootstrap", type=int)
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument(
        "--placebo", action="store_true", help="shuffle y (expects R² <= 0)"
    )
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = Config().apply_overrides(args.set)
    if args.listings:
        cfg.files.listings = args.listings
    if args.scores:
        cfg.files.scores = args.scores
    if args.repetitions is not None:
        cfg.protocol.n_repetitions = args.repetitions
    if args.bootstrap is not None:
        cfg.protocol.n_bootstrap = args.bootstrap
    if args.n_jobs is not None:
        cfg.protocol.n_jobs = args.n_jobs
    if args.output_dir:
        d = args.output_dir
        cfg.files.results, cfg.files.report, cfg.files.figure = (
            f"{d}/results.json",
            f"{d}/report.md",
            f"{d}/ga_convergence.png",
        )

    data = load_data(cfg)
    if args.placebo:
        data["y"] = np.random.default_rng(cfg.protocol.base_seed).permutation(data["y"])
        print("*** PLACEBO MODE: y shuffled; expected R² <= 0 and Spearman ≈ 0 ***")

    y, groups = data["y"], data["groups"]
    n_shops = len(np.unique(groups))
    print(
        f"{len(y)} listings | {n_shops} shops | y mean={y.mean():.4f} sd={y.std():.4f}"
    )

    t0 = time.time()
    result = evaluate(data, cfg)
    summary = summarize(y, result)
    samples = cluster_bootstrap(
        y, groups, result, cfg.protocol.n_bootstrap, cfg.protocol.base_seed
    )
    intervals = model_intervals(summary, samples)
    contrasts = paired_contrasts(summary, samples)
    words = word_selection_frequency(result["all_networks"])

    print_results(summary, intervals, contrasts, cfg)
    print_network(result["info"], cfg)
    print(f"\nTotal time: {time.time() - t0:.0f}s")

    plot_fitness_history(result["fitness_histories"], cfg.files.figure)
    write_markdown(
        cfg.files.report,
        summary,
        intervals,
        contrasts,
        cfg,
        len(y),
        n_shops,
        args.placebo,
        words,
    )
    Path(cfg.files.results).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.files.results, "w", encoding="utf-8") as f:
        json.dump(
            {
                "placebo": args.placebo,
                "config_used": {
                    **to_dict(cfg),
                    "protocol": {**to_dict(cfg.protocol), "cache_dir": ""},
                },
                "summary": summary,
                "intervals": intervals,
                "contrasts": contrasts,
                "network_info": result["info"],
                "word_selection_frequency": words,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved: {cfg.files.results}, {cfg.files.report}, {cfg.files.figure}")


if __name__ == "__main__":
    main()
