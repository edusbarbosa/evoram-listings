"""Typed hyperparameters. Every value can be overridden from the CLI with
`--set section.key=value`."""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, List


@dataclass
class Protocol:
    n_repetitions: int = 3  # repeated grouped K-fold
    k_outer: int = 5  # outer folds (train/test, split by shop)
    k_inner: int = 5  # inner folds (out-of-fold signals for GA)
    n_bootstrap: int = 1000  # shop-level bootstrap resamples
    base_seed: int = 4242  # differs from the seed used during tuning
    n_jobs: int = -1
    cache_dir: str = ""  # per-fold checkpoints (resume long runs)
    clone_desc_prefix_len: int = 300
    min_samples_after_purge: int = 20
    min_fraction_after_purge: float = 0.25


@dataclass
class Text:
    token_pattern: str = r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b"
    min_df_vocab: float = 0.0697665
    max_df_vocab: float = 0.85
    ngram_min: int = 1
    ngram_max: int = 2


@dataclass
class RAMGA:
    inputs_per_ram: int = 5  # n-tuple size of each RAM node
    extra_index_bits: int = 3  # extra bits per gene (resolution)
    shrinkage_k: float = 10.503  # Bayesian shrinkage of table cells
    vocab_divisor_ram: int = 2
    sample_divisor_ram: int = 8
    population_size: int = 80
    n_generations: int = 70
    crossover_rate: float = 0.90
    bit_mutation_factor: float = 2.0
    top_k_ensemble: int = 8
    max_jaccard_ensemble: float = 0.388866
    max_jaccard_fallback: float = 0.70
    hof_top_per_generation: int = 6
    negative_correlation_penalty: float = 0.001

    @property
    def bits_per_ram(self) -> int:
        return 1 << int(self.inputs_per_ram)


@dataclass
class Combiners:
    alpha_ridge_tab: float = 25.2816
    alpha_ridge_ram: float = 85.7297
    discount_factor: float = 0.93158
    affine_calibration_tau: float = 0.15258


@dataclass
class Files:
    listings: str = "data/public/listings.json"
    scores: str = "data/public/scores.json"
    results: str = "results/results.json"
    report: str = "results/report.md"
    figure: str = "results/ga_convergence.png"


@dataclass
class Config:
    files: Files = field(default_factory=Files)
    protocol: Protocol = field(default_factory=Protocol)
    text: Text = field(default_factory=Text)
    ram_ga: RAMGA = field(default_factory=RAMGA)
    combiners: Combiners = field(default_factory=Combiners)

    def apply_overrides(self, overrides: List[str]) -> "Config":
        for item in overrides:
            key, _, raw = item.partition("=")
            section, _, name = key.strip().partition(".")
            target = getattr(self, section, None)
            if target is None or not is_dataclass(target) or not hasattr(target, name):
                raise ValueError(f"Unknown parameter: {key!r}")
            current = getattr(target, name)
            value: Any = raw.strip()
            if isinstance(current, bool):
                value = value.lower() in ("1", "true", "yes")
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            setattr(target, name, value)
        return self


def to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    return obj
