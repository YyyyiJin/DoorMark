# Agent analysis (ollama_qwen3_pilot)

## 1. Do the explanations match the numbers?

| Method | Explanations | With a percentile claim | Claims | Unsupported claims | Explanations with one |
|---|---|---|---|---|---|
| agent_tier0 | 77 | 22 | 28 | 13 (46.4%) | 11 (14.3%) |
| agent_tier1 | 77 | 41 | 89 | 8 (9.0%) | 6 (7.8%) |
| agent_tier2 | 77 | 56 | 128 | 28 (21.9%) | 17 (22.1%) |
| agent_tier3 | 77 | 56 | 108 | 24 (22.2%) | 18 (23.4%) |

Tolerance ±5 percentile points (±2 for above/below and ranges), any age and any matching measure, so this is a lower bound. Examples of unsupported claims:

- agent_tier0, 204@4y: "above the 97th percentile"
- agent_tier0, 212@4y: "97th centile"
- agent_tier1, 204@7y: "132 cm (52nd percentile"
- agent_tier1, 207@7y: "above the 50th percentile"
- agent_tier2, 204@10y: "below the 50th percentile"
- agent_tier2, 207@0.75y: "81.77 cm (75th percentile"
- agent_tier3, 207@4y: "105 cm (50th percentile"
- agent_tier3, 207@14y: "50th percentile"

## 2. When the agent moves a child off the line, is it right?

| Method | Values | Corr(agent move, real move) | Real move per unit of agent move | Big moves (> 0.5 z) | Right direction | Height error on big moves: agent / keep_z (cm) | On the rest: agent / keep_z (cm) |
|---|---|---|---|---|---|---|---|
| agent_tier0 | 250 | -0.15 | -0.10 | 41 (16.4%) | 53.7% | 5.58 / 2.37 | 1.02 / 0.96 |
| agent_tier1 | 250 | 0.36 | 0.26 | 45 (18.0%) | 60.0% | 5.61 / 1.73 | 1.29 / 1.07 |
| agent_tier2 | 250 | 0.43 | 0.35 | 40 (16.0%) | 55.0% | 4.03 / 2.08 | 1.32 / 1.05 |
| agent_tier3 | 250 | 0.41 | 0.29 | 55 (22.0%) | 67.3% | 5.02 / 1.73 | 1.19 / 1.05 |

Figure: fig_moves.png (height values; dashed line = a perfect move).

**Calibrated agent** (keep_z plus 0.35 x the agent's move, on the same valid values; 0.35 is the dev pilot's tier-2 slope, so on dev this is in-sample and optimistic; the test answers are the real check):

| Method | Height MAE: agent / calibrated / keep_z (cm) | Weight MAE: agent / calibrated / keep_z (kg) |
|---|---|---|
| agent_tier0 | 1.86 / 1.25 / 1.22 | 1.37 / 1.19 / 1.28 |
| agent_tier1 | 2.29 / 1.43 / 1.22 | 1.95 / 1.32 / 1.28 |
| agent_tier2 | 1.77 / 1.26 / 1.22 | 1.63 / 1.27 / 1.28 |
| agent_tier3 | 2.17 / 1.37 / 1.22 | 1.68 / 1.23 / 1.28 |

## 3. What do the tools cost?

| Method | Forecasts | Median turns | Tool calls per forecast | Median output tokens | Median seconds | Height MAE (cm) |
|---|---|---|---|---|---|---|
| agent_tier0 | 77 | 1 | 0.0 | 2037 | 112 | 1.86 |
| agent_tier1 | 77 | 1 | 2.8 | 3750 | 212 | 2.29 |
| agent_tier2 | 77 | 2 | 2.5 | 3635 | 188 | 1.77 |
| agent_tier3 | 77 | 1 | 1.6 | 2995 | 150 | 2.17 |
