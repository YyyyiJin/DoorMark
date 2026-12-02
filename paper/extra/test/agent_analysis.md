# Agent analysis (main.jsonl)

## 1. Do the explanations match the numbers?

| Method | Explanations | With a percentile claim | Claims | Unsupported claims | Explanations with one |
|---|---|---|---|---|---|
| agent_tier0 | 791 | 262 | 342 | 155 (45.3%) | 132 (16.7%) |
| agent_tier1 | 790 | 451 | 1009 | 104 (10.3%) | 74 (9.4%) |
| agent_tier2 | 791 | 629 | 1275 | 222 (17.4%) | 162 (20.5%) |
| agent_tier3 | 791 | 529 | 957 | 227 (23.7%) | 161 (20.4%) |

Tolerance ±5 percentile points (±2 for above/below and ranges), any age and any matching measure, so this is a lower bound. Examples of unsupported claims:

- agent_tier0, 203@4y: "above the 97th percentile"
- agent_tier0, 206@4y: "97th percentile"
- agent_tier1, 206@7y: "125.5 cm (95th percentile"
- agent_tier1, 266@10y: "50th percentile"
- agent_tier2, 203@7y: "26.4 kg (near the 50th percentile"
- agent_tier2, 203@10y: "97th percentile"
- agent_tier3, 203@4y: "50th percentile"
- agent_tier3, 203@14y: "165.4 cm (50th percentile"

## 2. When the agent moves a child off the line, is it right?

| Method | Values | Corr(agent move, real move) | Real move per unit of agent move | Big moves (> 0.5 z) | Right direction | Height error on big moves: agent / keep_z (cm) | On the rest: agent / keep_z (cm) |
|---|---|---|---|---|---|---|---|
| agent_tier0 | 2566 | 0.31 | 0.19 | 449 (17.5%) | 66.1% | 3.77 / 1.50 | 1.05 / 0.83 |
| agent_tier1 | 2562 | 0.11 | 0.09 | 491 (19.2%) | 58.7% | 4.89 / 1.30 | 1.15 / 0.87 |
| agent_tier2 | 2566 | 0.15 | 0.11 | 436 (17.0%) | 58.9% | 4.42 / 1.30 | 1.20 / 0.88 |
| agent_tier3 | 2566 | 0.22 | 0.16 | 462 (18.0%) | 61.0% | 4.30 / 1.40 | 1.08 / 0.85 |

Figure: fig_moves.png (height values; dashed line = a perfect move).

**Calibrated agent** (keep_z plus 0.35 x the agent's move, on the same valid values; 0.35 is the dev pilot's tier-2 slope, so on dev this is in-sample and optimistic; the test answers are the real check):

| Method | Height MAE: agent / calibrated / keep_z (cm) | Weight MAE: agent / calibrated / keep_z (kg) |
|---|---|---|
| agent_tier0 | 1.56 / 0.98 / 0.96 | 1.45 / 1.08 / 1.11 |
| agent_tier1 | 1.93 / 1.11 / 0.96 | 2.15 / 1.28 / 1.11 |
| agent_tier2 | 1.80 / 1.08 / 0.96 | 2.10 / 1.27 / 1.11 |
| agent_tier3 | 1.72 / 1.04 / 0.96 | 1.80 / 1.19 / 1.11 |

## 3. What do the tools cost?

| Method | Forecasts | Median turns | Tool calls per forecast | Median output tokens | Median seconds | Height MAE (cm) |
|---|---|---|---|---|---|---|
| agent_tier0 | 791 | 1 | 0.0 | 2257 | 106 | 1.56 |
| agent_tier1 | 791 | 1 | 2.9 | 3441 | 172 | 1.93 |
| agent_tier2 | 791 | 2 | 2.4 | 3388 | 178 | 1.80 |
| agent_tier3 | 791 | 1 | 1.5 | 2932 | 144 | 1.72 |
