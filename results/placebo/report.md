# Results

> **PLACEBO RUN** (scores shuffled). Expected R² ≤ 0.

1000 listings, 346 shops. 10 repetitions × 5-fold CV, folds split **by shop** (no shop in train and test). Confidence intervals: bootstrap over 1000 shop resamples.

## Out-of-sample performance

| Model | R² [95% CI] | Spearman | MAE | RMSE |
|---|---|---|---|---|
| Tabular Ridge (baseline) | -0.0003 [-0.0007, -0.0000] | -0.0474 | 0.2441 | 0.2963 |
| Tab + RAM random wiring (title+desc) | -0.0003 [-0.0007, -0.0000] | -0.0474 | 0.2441 | 0.2963 |
| Tab + RAM-GA (title) | -0.0034 [-0.0057, -0.0016] | -0.0688 | 0.2444 | 0.2967 |
| Tab + RAM-GA (title+desc) | -0.0291 [-0.0393, -0.0198] | -0.0810 | 0.2467 | 0.3005 |

## Paired contrasts (Δ = A − B)

| Contrast | ΔR² [95% CI] | ΔSpearman [95% CI] | P(ΔR²>0) |
|---|---|---|---|
| RAM-GA (title+desc) over tabular baseline | -0.0288 [-0.0387, -0.0196]* | -0.0336 [-0.0701, +0.0038]  | 0.00 |
| RAM-GA (title) over tabular baseline | -0.0031 [-0.0050, -0.0015]* | -0.0214 [-0.0383, -0.0050]* | 0.00 |
| Evolved wiring over random wiring | -0.0288 [-0.0387, -0.0196]* | -0.0336 [-0.0701, +0.0038]  | 0.00 |
| Random wiring over tabular baseline | +0.0000 [+0.0000, +0.0000]  | +0.0000 [+0.0000, +0.0000]  | 0.06 |

`*` = interval excludes 0.

## Words wired into the leader nodes (share of 50 folds)

**TITLE**: conforto (64%), nasa (64%), extra (58%), luxo (56%), antialérgico (52%), firme (52%), macio (48%), fios (46%), lavável (46%), kit (44%), premium (44%), hotel (36%), pluma (36%), ortopédico (32%), percal (32%)

**DESCRIPTION**: original (24%), embalagem travesseiros (22%), melhor (22%), ajuda (18%), ombros (16%), dorme (14%), durma (14%), macia (14%), pronta (14%), tempo (14%), volume (14%), antialérgico (12%), características (12%), descanso (12%), formato (12%)

