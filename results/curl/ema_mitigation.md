# C5: does a curl mitigation save the long weight average?

Exploratory (PLAN.md amendment 10). Affine generator on the pinwheel, double-softmax field unless noted, 60,000 iterations, 5 seeds; ± is a 95% t interval.

Spread: the decay-0.9999 EMA's mean singular value over the live model's, at the final iteration. Rule: fixes ≥ 0.9, partly 0.5-0.9, does not help < 0.5.

| mitigation | rate, 2nd half (rad / 1k it.) | turn over the last 1/6 (rad) | EMA 0.9999 spread | verdict | MMD² live | MMD² EMA | W2 live | W2 EMA |
|---|---|---|---|---|---|---|---|---|
| none (C2) | -0.241 ± 0.006 | -2.46 ± 0.05 | 0.375 (0.37-0.38) | does not help | 0.0722 ± 0.0006 | 0.5766 | 0.535 | 1.086 |
| λ = 0.01 | +0.000 ± 0.001 | -0.01 ± 0.02 | 1.001 (1.00-1.01) | fixes | 0.0717 ± 0.0004 | 0.0715 | 0.525 | 0.524 |
| λ = 1e-3 | -0.251 ± 0.003 | -2.23 ± 0.10 | 0.431 (0.41-0.46) | does not help | 0.0707 ± 0.0012 | 0.4826 | 0.527 | 1.011 |
| λ = 0.01, annealed over the last 20% | -0.019 ± 0.001 | -1.03 ± 0.07 | 0.940 (0.93-0.94) | fixes | 0.0681 ± 0.0006 | 0.0808 | 0.528 | 0.524 |
| λ = 0.01, first half only | -0.243 ± 0.003 | -2.44 ± 0.08 | 0.418 (0.41-0.42) | does not help | 0.0680 ± 0.0005 | 0.4963 | 0.529 | 1.023 |
| Heun, η = 1 | -0.142 ± 0.005 | -1.40 ± 0.06 | 0.582 (0.56-0.60) | partly | 0.0703 ± 0.0001 | 0.2595 | 0.541 | 0.782 |
| EMA-pull, matched, β = 0.1 | -0.002 ± 0.000 | -0.02 ± 0.00 | 0.998 (1.00-1.00) | fixes | 0.0674 ± 0.0001 | 0.0677 | 0.529 | 0.529 |
| curl-free field | +0.002 ± 0.003 | -0.01 ± 0.07 | 1.001 (1.00-1.00) | fixes | 0.0617 ± 0.0006 | 0.0617 | 0.684 | 0.685 |
