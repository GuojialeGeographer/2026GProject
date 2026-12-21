# PyRestore — key results

All numbers below are read from the CSV files in this folder. They are produced by notebooks 02
and 03 (and, for the six-dimension spatial statistics, by the frozen submission run).

## Table A. PRS-11 agreement with human ratings (465 Shenzhen captures)

| PRS field | Pearson r | 95% CI | Spearman rho | MAE | Mean bias | n |
|---|---|---|---|---|---|---|
| Being-away | 0.572 | [0.507, 0.630] | 0.580 | 0.198 | -0.167 | 465 |
| Coherence | 0.108 | [0.017, 0.197] | 0.125 | 0.214 | +0.147 | 465 |
| Scope | 0.372 | [0.291, 0.448] | 0.360 | 0.168 | +0.076 | 465 |
| Fascination | 0.162 | [0.072, 0.249] | 0.179 | 0.215 | -0.144 | 465 |
| Four-dimension mean | 0.337 | [0.254, 0.415] | 0.341 | 0.107 | -0.022 | 465 |

## Table B. Spatial-block ridge benchmark (five longitude blocks, leave-one-block-out)

Target: human PRS-11 mean. Five longitude blocks of 93 captures with no buffer between them,
so captures near a block boundary can have close neighbours in the training blocks.
A demonstration that the output table feeds a downstream model, not a new perception model.

| Feature set | Features | Out-of-block R² | RMSE | Pearson r | Per-block R² range |
|---|---|---|---|---|---|
| CV-only (3 composition indices) | 3 | 0.062 | 0.125 | 0.254 | -0.094 to 0.118 |
| CV-only (7 CV descriptors) | 7 | 0.118 | 0.121 | 0.346 | -0.043 to 0.194 |
| VLM-only (4 PRS dimensions) | 4 | 0.150 | 0.119 | 0.388 | -0.015 to 0.208 |
| CV + VLM (11 features) | 11 | 0.172 | 0.117 | 0.416 | 0.023 to 0.252 |

## Table C. Six-dimension agreement with human ratings

| Dimension | Pearson r | 95% CI | Mean bias | Distinct predicted values | n |
|---|---|---|---|---|---|
| Safe | 0.259 | [0.172, 0.342] | +0.306 | 36 | 465 |
| Lively | -0.054 | [-0.145, 0.037] | -0.002 | 63 | 465 |
| Beautiful | 0.573 | [0.509, 0.631] | +0.149 | 52 | 465 |
| Wealthy | 0.407 | [0.328, 0.480] | +0.202 | 66 | 465 |
| Boring | 0.212 | [0.123, 0.297] | -0.028 | 60 | 465 |
| Depressing | 0.470 | [0.396, 0.538] | -0.418 | 38 | 465 |

## Table D. Spatial autocorrelation and local screening (k = 8)

| Score | n | k | Global Moran's I | Permutation p | Low-Low at two-sided p < 0.05 (unadjusted) | Low-Low after BH-FDR |
|---|---|---|---|---|---|---|
| PRS-11 four-dimension mean | 465 | 8 | 0.098 | 0.001 | 18 | 0 |
| Six-dimension Beautiful | 465 | 8 | 0.182 | 0.001 | 26 | 0 |

Files:

- [`prs11_validation_report.csv`](prs11_validation_report.csv): PRS-11 agreement and calibration (one row per target)
- [`prs11_ml_benchmark.csv`](prs11_ml_benchmark.csv): Spatial-block ridge benchmark
- [`prs11_spatial_stats.csv`](prs11_spatial_stats.csv): PRS-11 global Moran's I and local screening counts
- [`prs11_quality_report.csv`](prs11_quality_report.csv): Input, coordinate and analyzer coverage counts
- [`prs11_provenance.csv`](prs11_provenance.csv): Task, model, prompt, request and execution metadata
- [`sixdim_validation_report.csv`](sixdim_validation_report.csv): Six-dimension agreement and calibration
- [`sixdim_spatial_stats.csv`](sixdim_spatial_stats.csv): Six-dimension Beautiful: global Moran's I and local screening counts
