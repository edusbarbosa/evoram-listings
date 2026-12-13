#!/usr/bin/env bash
# Reproduces every result reported in README.md (about 10 minutes on one CPU core).
set -euo pipefail
export PYTHONHASHSEED=0

# 1. Main experiment: 10 repetitions x 5 folds, 1000 shop-level bootstrap resamples.
python -m ramga --repetitions 10 --bootstrap 1000 --output-dir results/main

# 2. Placebo: scores shuffled, expected R2 <= 0.
python -m ramga --repetitions 10 --bootstrap 1000 --placebo --output-dir results/placebo

# 3. Sensitivity: default hyperparameters instead of the tuned ones.
python -m ramga --repetitions 10 --bootstrap 1000 --output-dir results/untuned \
  --set ram_ga.inputs_per_ram=4 --set ram_ga.shrinkage_k=25 --set text.min_df_vocab=0.10 \
  --set ram_ga.top_k_ensemble=5 --set ram_ga.max_jaccard_ensemble=0.5 \
  --set combiners.alpha_ridge_ram=180 --set combiners.alpha_ridge_tab=25 \
  --set combiners.discount_factor=0.65 --set combiners.affine_calibration_tau=1.0
