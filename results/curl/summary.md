# Experiment C: when does the curl make samples circulate?

Exploratory (PLAN.md amendment 9). Script: `curl_toys.py`. 95% t intervals over seeds; 5 seeds per condition.

## C1: push of V along the rotation of a matched isotropic Gaussian

Correlation E[V·u] / (RMS|V| RMS|u|), u = R90 (x − mean), in %. 0 for any gradient field.

| data | double | row | none |
|---|---|---|---|
| pinwheel | -2.22 ± 0.54 | +1.43 ± 0.49 | +0.07 ± 0.38 |
| pinwheel-mirror | +2.36 ± 0.52 | -1.07 ± 0.44 | +0.02 ± 0.37 |
| swissroll | -0.48 ± 0.24 | +0.12 ± 0.27 | -0.01 ± 0.16 |
| swissroll-mirror | +0.53 ± 0.21 | -0.01 ± 0.27 | +0.11 ± 0.16 |
| ring | +0.24 ± 0.47 | +0.21 ± 0.35 | +0.07 ± 0.39 |
| bimodal | +0.19 ± 0.45 | -0.00 ± 0.40 | +0.23 ± 0.39 |

## C2: affine generator x = Aε + b (6,000 iterations)

Rate: slope of the gauge angle φ (rotation factor of A) over the second half, rad per 1,000 iterations.

| data | field | λ | rate | per seed | verdict | φ at the end (rad) | live MMD² |
|---|---|---|---|---|---|---|---|
| pinwheel | double | 0 | -0.254 ± 0.014 | -0.249 -0.269 -0.258 -0.258 -0.239 | rotates | -1.52 .. -1.39 | 0.0681 |
| pinwheel | none | 0 | -0.002 ± 0.014 | -0.009 -0.013 -0.008 +0.014 +0.006 | does not rotate | -0.09 .. +0.11 | 0.0617 |
| pinwheel-mirror | double | 0 | +0.234 ± 0.015 | +0.231 +0.224 +0.246 +0.247 +0.223 | rotates | +1.32 .. +1.48 | 0.0720 |
| pinwheel-mirror | none | 0 | +0.002 ± 0.018 | +0.018 -0.020 +0.002 -0.002 +0.012 | does not rotate | -0.06 .. +0.12 | 0.0647 |
| ring | double | 0 | +0.004 ± 0.010 | +0.017 +0.001 +0.003 -0.006 +0.005 | does not rotate | -0.06 .. +0.09 | 0.1825 |
| ring | none | 0 | -0.003 ± 0.011 | -0.001 -0.010 -0.003 -0.011 +0.012 | does not rotate | -0.17 .. +0.34 | 0.1675 |
| swissroll | double | 0 | -0.050 ± 0.007 | -0.044 -0.049 -0.051 -0.045 -0.059 | unclear | -0.34 .. -0.25 | 0.0448 |
| swissroll | none | 0 | -0.002 ± 0.006 | +0.001 -0.006 +0.003 -0.007 -0.002 | does not rotate | -0.22 .. +0.31 | 0.0407 |
| pinwheel | double | 0.001 | -0.202 ± 0.019 | -0.186 -0.213 -0.210 -0.215 -0.184 | does not lock | -1.32 .. -1.15 | 0.0695 |
| pinwheel | double | 0.01 | -0.017 ± 0.016 | -0.024 -0.007 -0.019 -0.002 -0.033 | locks | -0.51 .. -0.32 | 0.0714 |

- Pre-registered rule: the pinwheel rotates; the mirror has the opposite sign.

### Long runs (60,000 iterations): EMA of the weights

Spread = mean singular value of the EMA's A over the live A's, averaged over the last 20%. Predicted: (1 − d) / |1 − d e^{iω}| from the same run's rate ω.

| data | rate | spread, d = 0.99 (pred.) | spread, d = 0.999 (pred.) | spread, d = 0.9999 (pred.) | MMD² live | MMD² EMA 0.9999 | W2 live | W2 EMA 0.9999 |
|---|---|---|---|---|---|---|---|---|
| pinwheel | -0.241 ± 0.006 | 1.000 (1.000) | 0.971 (0.972) | 0.381 (0.383) | 0.0722 | 0.5766 | 0.535 | 1.086 |
| ring | +0.003 ± 0.004 | 1.000 (1.000) | 1.000 (1.000) | 0.998 (0.999) | 0.1812 | 0.1816 | 0.927 | 0.926 |

- Pre-registered rule (d = 0.9999, pinwheel): max |measured − predicted| over seeds = 0.007; the prediction holds (threshold 0.1).

## C3: rigid rotation of a k-arm template against the 5-arm pinwheel

Travel: change of φ over iterations 4,000-8,000, in periods 2π / lcm(5, k). Force: the scan's correlation of V with the rotation, over one period (min .. max, in %). MMD² over one period: the scan's min / mean / max at 48 angles. Cost of running = mean − min: a template that keeps turning spends equal time at every angle, so it averages the fit over the period instead of sitting at the best angle. (The MMD² logged during training is not used: the fixed evaluation samples are not exactly symmetric, so after many periods it tracks the absolute angle, not the phase; its correlation with the scan at the same phase is about 0.)

| template | data | field | travel per seed | verdict | force min .. max | MMD² over one period (min / mean / max) | cost of running |
|---|---|---|---|---|---|---|---|
| same | pinwheel | double | -0.00 +0.00 +0.00 -0.00 -0.00 | locks | -71.15 .. +70.20 | -0.0000 / 0.0953 / 0.1583 | — (locks) |
| same | pinwheel | none | -0.00 -0.00 +0.00 -0.00 -0.00 | locks | -60.71 .. +63.64 | -0.0000 / 0.0953 / 0.1583 | — (locks) |
| arms5 | pinwheel | double | -0.00 +0.00 +0.00 -0.00 +0.00 | locks | -69.14 .. +69.36 | 0.0377 / 0.1092 / 0.1664 | — (locks) |
| arms5 | pinwheel | none | -0.00 +0.00 +0.01 +0.00 +0.00 | locks | -52.68 .. +51.71 | 0.0377 / 0.1092 / 0.1664 | — (locks) |
| arms6 | pinwheel | double | -6.56 -6.27 -5.70 -6.76 -6.58 | runs | -3.09 .. -0.81 | 0.0890 / 0.0902 / 0.0915 | +0.0012 (+1.4%) |
| arms6 | pinwheel | none | -0.19 +0.53 +0.11 -0.56 -0.05 | locks | -1.33 .. +0.91 | 0.0890 / 0.0902 / 0.0915 | — (locks) |
| arms7 | pinwheel | double | -9.04 -8.77 -8.61 -9.17 -8.78 | runs | -2.77 .. -0.91 | 0.0800 / 0.0804 / 0.0810 | +0.0005 (+0.6%) |
| arms7 | pinwheel | none | -0.18 -0.14 +0.31 +0.42 -0.11 | locks | -0.95 .. +1.27 | 0.0800 / 0.0804 / 0.0810 | — (locks) |
| arms7 | pinwheel-mirror | double | +8.14 +9.55 +8.67 +8.78 +8.79 | runs | +0.85 .. +2.76 | 0.0783 / 0.0799 / 0.0814 | +0.0016 (+2.0%) |
| arms7 | pinwheel-mirror | none | -0.47 +0.01 +0.41 +0.03 +0.29 | locks | -1.21 .. +0.99 | 0.0783 / 0.0799 / 0.0814 | — (locks) |

## C4: 2D MLP (Experiment A setup) on chiral sets and their mirror images

jac_skew = E[J21 − J12] / √(2 E‖J‖²_F): the sine of the map's mean tilt (0 for an OT map). `nonem` is the unnormalized, curl-free field rescaled to the double field's RMS.

| data | variant | jac_skew | per seed | map asym. | OT gap / transport | W2 late |
|---|---|---|---|---|---|---|
| swissroll | skew-base | +0.068 ± 0.252 | +0.023 -0.060 +0.424 -0.057 +0.010 | 1.121 | 0.867 | 0.221 |
| swissroll | skew-lam1e-02 | -0.002 ± 0.045 | +0.036 -0.004 -0.055 -0.015 +0.029 | 0.302 | 0.167 | 0.212 |
| swissroll | skew-nonem-lam1e-02 | +0.012 ± 0.024 | +0.040 -0.009 +0.017 +0.012 -0.002 | 0.307 | 0.218 | 0.255 |
| swissroll-mirror | skew-base | +0.040 ± 0.066 | +0.097 +0.009 -0.036 +0.070 +0.061 | 0.900 | 0.875 | 0.197 |
| swissroll-mirror | skew-lam1e-02 | +0.017 ± 0.047 | +0.065 +0.008 +0.047 -0.017 -0.019 | 0.259 | 0.147 | 0.225 |
| swissroll-mirror | skew-nonem-lam1e-02 | -0.014 ± 0.031 | +0.023 -0.028 -0.011 -0.045 -0.008 | 0.272 | 0.229 | 0.267 |
| pinwheel | skew-base | +0.073 ± 0.198 | -0.006 +0.357 +0.001 +0.000 +0.012 | 1.031 | 0.936 | 0.219 |
| pinwheel | skew-lam1e-02 | -0.010 ± 0.030 | +0.009 -0.045 +0.008 -0.024 +0.004 | 0.234 | 0.247 | 0.195 |
| pinwheel | skew-nonem-lam1e-02 | -0.002 ± 0.016 | +0.011 -0.022 -0.006 +0.005 +0.003 | 0.171 | 0.169 | 0.225 |
| pinwheel-mirror | skew-base | -0.081 ± 0.176 | -0.006 -0.198 +0.016 +0.050 -0.265 | 0.847 | 0.928 | 0.212 |
| pinwheel-mirror | skew-lam1e-02 | +0.022 ± 0.017 | +0.007 +0.010 +0.025 +0.034 +0.037 | 0.228 | 0.241 | 0.206 |
| pinwheel-mirror | skew-nonem-lam1e-02 | +0.002 ± 0.015 | +0.011 -0.009 +0.001 -0.010 +0.016 | 0.176 | 0.154 | 0.220 |
| ring | skew-lam1e-02 | +0.001 ± 0.022 | +0.004 -0.021 -0.006 -0.001 +0.029 | 0.052 | 0.067 | 0.260 |

- swissroll / swissroll-mirror, λ = 0.01: tilt -0.002 / +0.017; not chiral by the pre-registered rule; curl-free field |tilt| 0.012 / 0.014; not curl-driven.
- pinwheel / pinwheel-mirror, λ = 0.01: tilt -0.010 / +0.022; not chiral by the pre-registered rule; curl-free field |tilt| 0.002 / 0.002; not curl-driven.
