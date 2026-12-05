**Table 6.** Exploratory subgroups (chosen after the main test results). Top: in how many of the 26 groups (age band at cutoff x measure x horizon x percentile swing in the 12 months before the cutoff) each method's paired difference from keep-percentile has a 95% CI (child bootstrap, 2,000 resamples) wholly above 0 (worse), wholly below 0 (better) or spanning 0. Bottom: ages 10-18 y with a swing of 10 points or more.

| Method | Worse | No clear difference | Better |
|---|---|---|---|
| z-trend | 7 | 9 | 10 |
| ridge on z | 4 | 10 | 12 |
| agent tier 0 | 18 | 8 | 0 |
| agent tier 1 | 23 | 3 | 0 |
| agent tier 2 | 21 | 5 | 0 |
| agent tier 3 | 21 | 5 | 0 |
| agent pct_retry (exploratory) | 11 | 15 | 0 |

| Target | Children / forecasts | Method | MAE | Within 1 cm / 0.5 kg | Bias | vs keep-percentile [95% CI] |
|---|---|---|---|---|---|---|
| height +6 mo | 29 / 41 | keep-percentile | 1.01 | 54% | -0.36 |  |
| height +6 mo | 29 / 41 | z-trend | 0.52 | 88% | -0.23 | -0.49 [-0.63, -0.34] |
| height +6 mo | 29 / 41 | ridge on z | 0.64 | 76% | -0.47 | -0.37 [-0.50, -0.23] |
| height +6 mo | 29 / 41 | agent tier 0 | 0.91 | 66% | +0.31 | -0.10 [-0.46, +0.29] |
| height +6 mo | 29 / 41 | agent tier 1 | 1.27 | 63% | +0.42 | +0.26 [-0.16, +0.72] |
| height +6 mo | 29 / 41 | agent tier 2 | 1.15 | 59% | +0.37 | +0.14 [-0.22, +0.54] |
| height +6 mo | 29 / 41 | agent tier 3 | 0.94 | 73% | +0.45 | -0.07 [-0.50, +0.41] |
| height +6 mo | 29 / 41 | agent pct_retry (exploratory) | 1.33 | 46% | +0.10 | +0.31 [+0.03, +0.63] |
| height +12 mo | 29 / 41 | keep-percentile | 1.72 | 34% | -0.85 |  |
| height +12 mo | 29 / 41 | z-trend | 1.14 | 59% | -0.57 | -0.58 [-0.84, -0.31] |
| height +12 mo | 29 / 41 | ridge on z | 1.62 | 37% | -0.95 | -0.10 [-0.17, -0.01] |
| height +12 mo | 29 / 41 | agent tier 0 | 2.21 | 22% | +0.74 | +0.50 [-0.16, +1.24] |
| height +12 mo | 29 / 41 | agent tier 1 | 2.55 | 24% | +0.89 | +0.83 [+0.13, +1.59] |
| height +12 mo | 29 / 41 | agent tier 2 | 2.26 | 29% | +0.84 | +0.54 [-0.08, +1.21] |
| height +12 mo | 29 / 41 | agent tier 3 | 1.97 | 27% | +0.83 | +0.25 [-0.34, +0.91] |
| height +12 mo | 29 / 41 | agent pct_retry (exploratory) | 1.88 | 37% | -0.13 | +0.16 [-0.14, +0.50] |
| weight +6 mo | 31 / 39 | keep-percentile | 1.24 | 18% | -0.41 |  |
| weight +6 mo | 31 / 39 | z-trend | 0.95 | 26% | +0.12 | -0.28 [-0.56, -0.02] |
| weight +6 mo | 31 / 39 | ridge on z | 0.92 | 36% | -0.21 | -0.32 [-0.51, -0.13] |
| weight +6 mo | 31 / 39 | agent tier 0 | 1.38 | 36% | +0.72 | +0.14 [-0.33, +0.59] |
| weight +6 mo | 31 / 39 | agent tier 1 | 3.65 | 13% | +2.06 | +2.42 [+1.11, +4.10] |
| weight +6 mo | 31 / 39 | agent tier 2 | 1.58 | 23% | +0.44 | +0.34 [-0.11, +0.78] |
| weight +6 mo | 31 / 39 | agent tier 3 | 1.64 | 23% | +0.72 | +0.41 [-0.04, +0.83] |
| weight +6 mo | 31 / 39 | agent pct_retry (exploratory) | 1.34 | 23% | -0.04 | +0.10 [-0.13, +0.34] |
| weight +12 mo | 31 / 39 | keep-percentile | 1.66 | 18% | -0.24 |  |
| weight +12 mo | 31 / 39 | z-trend | 1.80 | 28% | +0.86 | +0.13 [-0.57, +0.79] |
| weight +12 mo | 31 / 39 | ridge on z | 1.50 | 18% | +0.11 | -0.17 [-0.44, +0.09] |
| weight +12 mo | 31 / 39 | agent tier 0 | 3.33 | 10% | +2.19 | +1.66 [+0.83, +2.52] |
| weight +12 mo | 31 / 39 | agent tier 1 | 4.86 | 8% | +2.90 | +3.20 [+1.82, +4.76] |
| weight +12 mo | 31 / 39 | agent tier 2 | 3.12 | 5% | +1.67 | +1.45 [+0.66, +2.21] |
| weight +12 mo | 31 / 39 | agent tier 3 | 3.65 | 5% | +1.99 | +1.99 [+1.17, +2.82] |
| weight +12 mo | 31 / 39 | agent pct_retry (exploratory) | 1.96 | 10% | +0.27 | +0.29 [-0.04, +0.65] |
