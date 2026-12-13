# Results

1000 listings, 346 shops. 10 repetitions × 5-fold CV, folds split **by shop** (no shop in train and test). Confidence intervals: bootstrap over 1000 shop resamples.

## Out-of-sample performance

| Model | R² [95% CI] | Spearman | MAE | RMSE |
|---|---|---|---|---|
| Tabular Ridge (baseline) | +0.0437 [+0.0083, +0.0779] | +0.1965 | 0.2366 | 0.2904 |
| Tab + RAM random wiring (title+desc) | +0.0466 [+0.0147, +0.0770] | +0.2039 | 0.2360 | 0.2900 |
| Tab + RAM-GA (title) | +0.0622 [+0.0168, +0.1054] | +0.2225 | 0.2325 | 0.2876 |
| Tab + RAM-GA (title+desc) | +0.0758 [+0.0236, +0.1269] | +0.2598 | 0.2296 | 0.2855 |

## Paired contrasts (Δ = A − B)

| Contrast | ΔR² [95% CI] | ΔSpearman [95% CI] | P(ΔR²>0) |
|---|---|---|---|
| RAM-GA (title+desc) over tabular baseline | +0.0321 [+0.0028, +0.0596]* | +0.0633 [+0.0154, +0.1157]* | 0.99 |
| RAM-GA (title) over tabular baseline | +0.0184 [+0.0018, +0.0350]* | +0.0260 [-0.0070, +0.0603]  | 0.98 |
| Evolved wiring over random wiring | +0.0293 [+0.0005, +0.0543]* | +0.0559 [+0.0197, +0.0937]* | 0.98 |
| Random wiring over tabular baseline | +0.0028 [-0.0032, +0.0094]  | +0.0074 [-0.0083, +0.0229]  | 0.82 |

`*` = interval excludes 0.

## Words wired into the leader nodes (share of 50 folds)

**TITLE**: kit (80%), fios (74%), confortável (66%), alto (60%), conforto (60%), ortopédico (54%), cervical (42%), toque (42%), antialérgico (40%), travesseiro (40%), luxo (38%), percal (38%), macio (34%), travesseiros (32%), fibra (30%)

**DESCRIPTION**: corpo (46%), mantendo (40%), composição (36%), design (28%), ajuda (24%), dia dia (24%), perfeito (24%), tecido poliéster (24%), branco (18%), tenha (16%), deforma (14%), medida (14%), tnt (14%), conteúdo (12%), conteúdo embalagem (12%)

