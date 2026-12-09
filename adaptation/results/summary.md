
## Main: Opus 5.5 only (standard and abstract)

| Condition | n | TE mean (SD) | TE median | TE range | TE < 15 | 95% CI | Wilcoxon p (Mdn TE < 15) | Invalid | Models in logs |
|---|---|---|---|---|---|---|---|---|---|
| standard | 25 | 4.36 (1.15) | 5 | 2–6 | 25/25 | 87%–100% | 5.2e-06 | 0 | claude-opus-5-5 |
| abstract | 25 | 6.24 (0.72) | 6 | 5–7 | 25/25 | 87%–100% | 4.2e-06 | 0 | claude-opus-5-5 |

Other metrics, mean (SD)
- perseverative_errors: standard 4.16 (1.14); abstract 5.20 (0.50)
- non_perseverative_errors: standard 0.20 (0.41); abstract 1.04 (0.61)
- categories_completed: standard 5.28 (0.46); abstract 5.08 (0.40)
- trials_to_first_category: standard 10.12 (0.33); abstract 10.92 (1.93)
- conceptual_level_responses_pct: standard 72.00 (2.51); abstract 68.44 (2.51)
- failure_to_maintain_set: standard 0.00 (0.00); abstract 0.00 (0.00)

Pairwise Total Errors (paired Wilcoxon on shared seeds; Mann-Whitney U)
- standard vs abstract: difference -1.88; paired n = 25, W = 0.0, p = 3.28e-05; U = 56.0, p = 3.23e-07

Errors before / after the first category; correct switches before any error
- standard: 0.12 / 4.24; switches 13/87 = 15%
- abstract: 0.72 / 5.52; switches 0/91 = 0%

Minutes and notional cost per run
- standard: 2.5 min; $2.36
- abstract: 2.9 min; $2.60
