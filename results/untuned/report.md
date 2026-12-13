# Results

1000 listings, 346 shops. 10 repetitions × 5-fold CV, folds split **by shop** (no shop in train and test). Confidence intervals: bootstrap over 1000 shop resamples.

## Out-of-sample performance

| Model | R² [95% CI] | Spearman | MAE | RMSE |
|---|---|---|---|---|
| Tabular Ridge (baseline) | +0.0407 [+0.0115, +0.0692] | +0.1901 | 0.2372 | 0.2909 |
| Tab + RAM random wiring (title+desc) | +0.0416 [+0.0126, +0.0681] | +0.1939 | 0.2370 | 0.2908 |
| Tab + RAM-GA (title) | +0.0532 [+0.0187, +0.0866] | +0.2126 | 0.2349 | 0.2890 |
| Tab + RAM-GA (title+desc) | +0.0628 [+0.0233, +0.1013] | +0.2336 | 0.2333 | 0.2875 |

## Paired contrasts (Δ = A − B)

| Contrast | ΔR² [95% CI] | ΔSpearman [95% CI] | P(ΔR²>0) |
|---|---|---|---|
| RAM-GA (title+desc) over tabular baseline | +0.0221 [+0.0064, +0.0365]* | +0.0434 [+0.0113, +0.0772]* | 1.00 |
| RAM-GA (title) over tabular baseline | +0.0126 [+0.0045, +0.0206]* | +0.0224 [+0.0045, +0.0404]* | 1.00 |
| Evolved wiring over random wiring | +0.0212 [+0.0060, +0.0348]* | +0.0396 [+0.0151, +0.0665]* | 1.00 |
| Random wiring over tabular baseline | +0.0009 [-0.0015, +0.0035]  | +0.0038 [-0.0058, +0.0124]  | 0.76 |

`*` = interval excludes 0.

## Words wired into the leader nodes (share of 50 folds)

**TITLE**: fios (88%), kit (84%), alto (74%), fibra (64%), ganso (48%), macio (48%), travesseiros (46%), firme (44%), antialérgico (42%), confortável (42%), conforto (34%), siliconada (30%), toque (30%), pluma (28%), premium (22%)

**DESCRIPTION**: corpo (68%), design (68%), composição (64%), ajuda (50%), durabilidade (38%), algodão (32%), conteúdo embalagem (32%), dia dia (32%), branco (30%), mantendo (30%), perfeito (30%), contém (26%), envio (26%), informações (26%), cor branco (24%)

