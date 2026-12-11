# C7: late map motion, hidden spin and the long weight average on 16-d image latents

Exploratory (PLAN.md amendment 12). Script: `map_motion.py`. Seeds 0-2; ± is a 95% t interval over seeds. Late window: the second half of training. 256 fixed probe noise vectors, snapshotted every 10 iterations.

- Residual: the late mean E‖V‖² over the probes' total output variance (how far from fitted).
- MSD slope: of log MSD(lag) against log lag; 0 = jitter around a fixed map (plateau), 1 = diffusion, 2 = steady drift or rotation.
- Decorrelation r(lag) = MSD(lag) / (2 × output variance): 0 = the same map, 1 = as unrelated as two independent maps.
- Spin: antisymmetric part S of the probes' lag covariance. Consistency is the cosine between the two window halves' S (about 0 for noise, 1 for one plane spinning steadily). The cross-validated rate is the rotation of the top plane of one half's S, measured on the other half (0 on average for noise).
- EMA spread: √tr Cov of the averaged generator's outputs over the live one's. Output EMA: the same decay applied to the outputs of fixed noise, which is what a weight average does to a linear generator.
- Lag-matched: the live checkpoints' FD weighted by the EMA's own weights (evaluations every 2,500 iterations), i.e. the mean quality of what the average is made of.

## mnist

| generator | field | residual E‖V‖² / var | MSD slope: 10-100 / 100-1k / 1k-10k it. | decorrelation r(10,000) | spin at 1,000 it.: consistency; cross-val. rate (rad / 1k it.) | EMA 0.9999 spread: weights / outputs | FD: live (lag-matched) → weight EMA → output EMA | averaging effect on FD (weight EMA − lag-matched) | motion; spin; averaging |
|---|---|---|---|---|---|---|---|---|---|
| affine | double softmax | 0.1186 | 1.24 / 0.79 / 1.36 ± 0.04 | 0.077 | +0.77 (min +0.69); +0.054 ± +0.014 | 0.946 / 0.946 | 218.9 → 228.1 → 228.2 | +9.2 ± +2.6 (+4%) | diffusive; spin; neutral |
| affine | curl-free | 0.0985 | 1.24 / 0.68 / 0.91 ± 0.03 | 0.020 | +0.10 (min +0.05); +0.016 ± +0.027 | 0.989 / 0.988 | 319.7 → 321.4 → 321.5 | +1.7 ± +6.9 (+1%) | diffusive; no spin; neutral |
| affine | double, λ = 0.01 | 0.1185 | 1.23 / 0.65 / 0.43 ± 0.03 | 0.006 | +0.08 (min -0.02); +0.029 ± +0.111 | 0.998 / 0.998 | 218.4 → 219.0 → 219.0 | +0.6 ± +2.0 (+0%) | diffusive; no spin; neutral |
| mlp16 | double softmax | 0.0813 | 0.40 / 0.50 / 0.80 ± 0.07 | 0.089 | +0.16 (min -0.00); +0.005 ± +0.031 | 0.991 / 0.954 | 80.0 → 78.8 → 87.5 | -1.2 ± +5.7 (-2%) | diffusive; no spin; neutral |
| mlp16 | curl-free | 576675365.1719 | 1.31 / 1.02 / 1.15 ± 0.77 | 0.213 | +0.54 (min +0.27); +0.026 ± +0.071 | 0.893 / 0.909 | 1112.7 → 1110.6 → 1127.6 | -2.2 ± +31.8 (-0%) | diffusive; no spin; neutral |
| mlp16 | double, λ = 0.01 | 0.0854 | 0.29 / 0.38 / 0.55 ± 0.11 | 0.033 | +0.15 (min +0.02); +0.010 ± +0.034 | 0.996 / 0.986 | 80.2 → 79.1 → 81.7 | -1.1 ± +4.9 (-1%) | diffusive; no spin; neutral |
| mlp64 | double softmax | 0.0930 | 0.73 / 0.59 / 0.71 ± 0.13 | 0.205 | +0.00 (min -0.34); -0.002 ± +0.051 | 0.993 / 0.914 | 42.5 → 40.0 → 55.9 | -2.4 ± +5.5 (-6%) | diffusive; no spin; helps |
| mlp64 | curl-free | 13122110.5368 | 1.01 / 1.55 / 1.49 ± 0.73 | 0.686 | +0.01 (min -0.23); -0.010 ± +0.084 | 4.662 / 7.076 | 393.8 → 503.7 → 1226.8 | +109.9 ± +406.9 (+28%) | diffusive; no spin; neutral |
| mlp64 | double, λ = 0.01 | 0.0939 | 0.67 / 0.46 / 0.37 ± 0.07 | 0.047 | -0.02 (min -0.16); -0.007 ± +0.052 | 1.001 / 0.983 | 48.0 → 45.1 → 49.7 | -2.9 ± +2.9 (-6%) | bounded; no spin; helps |
| mlp512 | double softmax | 0.0858 | 0.99 / 0.64 / 0.42 ± 0.03 | 0.623 | -0.06 (min -0.14); -0.005 ± +0.038 | 1.000 / 0.704 | 44.5 → 34.5 → 133.1 | -10.0 ± +11.3 (-22%) | diffusive; no spin; helps |
| mlp512 | curl-free | 0.0071 | 1.12 / 0.83 / 0.40 ± 0.36 | 0.655 | -0.20 (min -0.26); -0.068 ± +0.163 | 0.346 / 0.803 | 84.0 → 70.1 → 214.8 | -13.9 ± +20.8 (-17%) | bounded; no spin; helps |
| mlp512 | double, λ = 0.01 | 0.0928 | 0.70 / 0.53 / 0.28 ± 0.01 | 0.108 | -0.03 (min -0.27); +0.001 ± +0.099 | 1.012 / 0.957 | 45.3 → 38.2 → 51.5 | -7.1 ± +4.5 (-16%) | bounded; no spin; helps |

Secondary (means over seeds): MMD² and latent W2 of live (lag-matched) → weight EMA → output EMA at decay 0.9999; field rotation share; for the affine generator, C6's input-space rotation.

| generator | field | MMD² ×1e3 | latent W2 | class KL | field rotation share | affine: net rate; coherence |
|---|---|---|---|---|---|---|
| affine | double softmax | 10.03 → 12.44 → 12.44 | 2.94 → 2.86 → 2.86 | 0.126 → 0.134 → 0.134 | 0.389 | 0.085; 0.27 |
| affine | curl-free | 52.38 → 52.23 → 52.23 | 3.28 → 3.26 → 3.26 | 0.104 → 0.104 → 0.104 | 0.000 | 0.030; 0.11 |
| affine | double, λ = 0.01 | 9.62 → 9.56 → 9.56 | 2.95 → 2.95 → 2.95 | 0.133 → 0.133 → 0.133 | 0.401 | 0.007; 0.02 |
| mlp16 | double softmax | 5.25 → 5.30 → 8.95 | 2.21 → 2.19 → 2.16 | 0.022 → 0.022 → 0.025 | 0.335 | — |
| mlp16 | curl-free | 1146.95 → 1142.68 → 1151.83 | 136.79 → 128.86 → 133.99 | 0.460 → 0.446 → 0.470 | 0.000 | — |
| mlp16 | double, λ = 0.01 | 3.99 → 3.69 → 4.35 | 2.23 → 2.21 → 2.20 | 0.020 → 0.020 → 0.020 | 0.342 | — |
| mlp64 | double softmax | 1.27 → 0.78 → 6.18 | 2.13 → 2.09 → 2.03 | 0.008 → 0.006 → 0.008 | 0.327 | — |
| mlp64 | curl-free | 349.29 → 455.39 → 986.44 | 54.05 → 32.04 → 57.17 | 0.250 → 0.500 → 0.654 | 0.000 | — |
| mlp64 | double, λ = 0.01 | 1.02 → 0.54 → 0.65 | 2.19 → 2.17 → 2.16 | 0.013 → 0.013 → 0.014 | 0.369 | — |
| mlp512 | double softmax | 2.23 → 3.66 → 63.67 | 2.25 → 2.12 → 2.13 | 0.011 → 0.015 → 0.032 | 0.357 | — |
| mlp512 | curl-free | 17.43 → 10.56 → 54.35 | 25.01 → 7.90 → 19.00 | 0.028 → 0.041 → 0.108 | 0.000 | — |
| mlp512 | double, λ = 0.01 | 1.92 → 1.04 → 1.70 | 2.18 → 2.14 → 2.12 | 0.012 → 0.010 → 0.011 | 0.356 | — |

### mnist: weight midpoint vs output midpoint of two late checkpoints

Each cell: decorrelation r of the two maps; FD of the endpoints (mean) / weight midpoint / output midpoint; spread of the weight midpoint / output midpoint over the endpoints'. Means over all pairs at that lag and over seeds.

| generator | field | lag 10,000 | lag 30,000 | lag 50,000 |
|---|---|---|---|---|
| affine | double softmax | 0.08; 217.8 / 220.3 / 220.3; 0.98 / 0.98 | 0.45; 217.8 / 250.9 / 250.9; 0.88 / 0.88 | 0.79; 217.9 / 333.9 / 333.9; 0.78 / 0.78 |
| affine | curl-free | 0.02; 318.9 / 319.8 / 319.8; 1.00 / 1.00 | 0.06; 319.2 / 322.2 / 322.2; 0.99 / 0.99 | 0.10; 320.5 / 324.1 / 324.1; 0.97 / 0.97 |
| affine | double, λ = 0.01 | 0.01; 218.0 / 218.2 / 218.2; 1.00 / 1.00 | 0.01; 218.1 / 218.4 / 218.4; 1.00 / 1.00 | 0.01; 218.7 / 218.8 / 218.8; 1.00 / 1.00 |
| mlp16 | double softmax | 0.09; 83.1 / 82.3 / 86.1; 1.00 / 0.98 | 0.29; 83.1 / 82.8 / 101.6; 0.99 / 0.93 | 0.47; 83.3 / 85.5 / 124.7; 0.97 / 0.88 |
| mlp16 | curl-free | 0.24; 1111.1 / 1111.0 / 1118.1; 0.98 / 0.99 | 0.66; 1115.3 / 1114.1 / 1128.6; 0.93 / 0.96 | 0.50; 1136.2 / 1133.4 / 1154.3; 0.92 / 0.93 |
| mlp16 | double, λ = 0.01 | 0.04; 80.3 / 79.3 / 80.9; 1.00 / 0.99 | 0.08; 80.6 / 80.7 / 83.8; 0.99 / 0.98 | 0.12; 82.3 / 85.9 / 87.7; 0.98 / 0.97 |
| mlp64 | double softmax | 0.20; 43.1 / 41.4 / 51.6; 1.00 / 0.95 | 0.42; 43.0 / 41.8 / 75.2; 0.99 / 0.89 | 0.54; 42.5 / 44.1 / 100.7; 0.98 / 0.85 |
| mlp64 | curl-free | 0.81; 925.0 / 978.3 / 1061.4; 0.90 / 0.96 | 1.94; 918.7 / 1220.1 / 1444.4; 0.59 / 0.95 | 2.76; 887.3 / 1298.4 / 1666.8; 0.38 / 0.98 |
| mlp64 | double, λ = 0.01 | 0.05; 47.9 / 46.4 / 49.3; 1.00 / 0.99 | 0.06; 47.8 / 46.2 / 49.8; 0.99 / 0.99 | 0.07; 47.1 / 45.2 / 49.1; 0.99 / 0.98 |
| mlp512 | double softmax | 0.61; 44.6 / 36.9 / 88.9; 0.99 / 0.83 | 0.84; 44.2 / 46.0 / 140.5; 0.98 / 0.76 | 0.89; 42.1 / 58.4 / 157.0; 0.96 / 0.74 |
| mlp512 | curl-free | 0.78; 74.3 / 64.1 / 121.2; 0.67 / 0.80 | 0.98; 74.6 / 89.2 / 160.6; 0.45 / 0.80 | 1.02; 76.0 / 108.5 / 174.0; 0.31 / 0.83 |
| mlp512 | double, λ = 0.01 | 0.11; 45.2 / 40.7 / 49.3; 1.01 / 0.97 | 0.13; 45.4 / 41.9 / 51.1; 0.99 / 0.97 | 0.13; 46.6 / 46.1 / 52.1; 0.97 / 0.97 |

### mnist: uniform averages of the late checkpoints over longer windows

Each cell: FD of the checkpoints (mean) / their uniform weight average / their uniform output average; in brackets, the weight average's FD change over the checkpoints' mean (seed range). Means over seeds.

| generator | field | window 10,000 | window 20,000 | window 50,000 |
|---|---|---|---|---|
| affine | double softmax | 219.6 / 222.2 / 222.2 (+1 to +2%) | 219.4 / 226.7 / 226.7 (+3 to +4%) | 217.8 / 261.6 / 261.6 (+19 to +21%) |
| affine | curl-free | 320.4 / 321.0 / 321.0 (+0 to +0%) | 319.5 / 320.8 / 320.8 (+0 to +1%) | 319.2 / 322.8 / 322.8 (+1 to +1%) |
| affine | double, λ = 0.01 | 218.4 / 218.6 / 218.6 (-0 to +0%) | 218.1 / 218.4 / 218.4 (+0 to +0%) | 218.1 / 218.5 / 218.5 (+0 to +0%) |
| mlp16 | double softmax | 79.3 / 78.2 / 82.2 (-3 to -0%) | 80.7 / 79.5 / 87.7 (-3 to +0%) | 83.1 / 82.4 / 106.7 (-3 to +3%) |
| mlp16 | curl-free | 1096.9 / 1103.8 / 1116.7 (-1 to +1%) | 1104.0 / 1106.6 / 1121.4 (-1 to +1%) | 1115.3 / 1113.3 / 1137.0 (-6 to +1%) |
| mlp16 | double, λ = 0.01 | 80.2 / 79.5 / 81.3 (-2 to -0%) | 78.7 / 77.7 / 80.1 (-3 to -1%) | 80.6 / 80.4 / 84.3 (-3 to +2%) |
| mlp64 | double softmax | 42.5 / 40.7 / 49.4 (-5 to -4%) | 43.3 / 41.3 / 58.5 (-6 to -3%) | 43.0 / 40.8 / 85.4 (-14 to +7%) |
| mlp64 | curl-free | 287.4 / 327.0 / 472.8 (-10 to +18%) | 376.5 / 422.8 / 521.2 (-25 to +17%) | 918.7 / 1232.0 / 1652.0 (+12 to +64%) |
| mlp64 | double, λ = 0.01 | 47.8 / 46.4 / 49.0 (-3 to -3%) | 47.9 / 45.7 / 49.5 (-5 to -5%) | 47.8 / 44.9 / 50.6 (-7 to -5%) |
| mlp512 | double softmax | 45.3 / 35.1 / 84.2 (-29 to -15%) | 46.3 / 37.0 / 118.2 (-29 to -14%) | 44.2 / 53.2 / 236.4 (-13 to +59%) |
| mlp512 | curl-free | 82.1 / 63.9 / 131.3 (-25 to -18%) | 83.7 / 69.3 / 171.0 (-23 to -14%) | 74.6 / 94.4 / 255.7 (-2 to +54%) |
| mlp512 | double, λ = 0.01 | 46.4 / 41.5 / 50.0 (-11 to -9%) | 45.4 / 39.2 / 51.2 (-17 to -11%) | 45.4 / 39.6 / 53.6 (-15 to -12%) |

### mnist: weight travel, map travel and nonlinearity between late checkpoints

Cells: relative weight distance ‖θ_b − θ_a‖ / ‖θ_a‖; decorrelation r of the two maps; nonlinearity κ = E‖f(θ_mid)(ε) − ½(f_a + f_b)(ε)‖² / E‖½(f_a − f_b)(ε)‖² (0 for a generator linear in its weights, where the weight average is the output average). Means over pairs at that lag and seeds.

| generator | field | lag 10,000 | lag 30,000 | lag 50,000 |
|---|---|---|---|---|
| affine | double softmax | 0.3837; 0.08; 0.00 | 0.9300; 0.45; 0.00 | 1.2422; 0.79; 0.00 |
| affine | curl-free | 0.1868; 0.02; 0.00 | 0.3308; 0.06; 0.00 | 0.4355; 0.10; 0.00 |
| affine | double, λ = 0.01 | 0.1140; 0.01; 0.00 | 0.1159; 0.01; 0.00 | 0.1172; 0.01; 0.00 |
| mlp16 | double softmax | 0.1184; 0.09; 0.08 | 0.2779; 0.29; 0.29 | 0.4186; 0.47; 0.49 |
| mlp16 | curl-free | 0.1249; 0.24; 0.02 | 0.2488; 0.66; 0.07 | 0.2860; 0.50; 0.08 |
| mlp16 | double, λ = 0.01 | 0.1017; 0.04; 0.04 | 0.2401; 0.08; 0.13 | 0.3607; 0.12; 0.25 |
| mlp64 | double softmax | 0.1945; 0.20; 0.21 | 0.3380; 0.42; 0.46 | 0.4573; 0.54; 0.63 |
| mlp64 | curl-free | 0.3904; 0.81; 0.14 | 0.8323; 1.94; 0.36 | 1.0439; 2.76; 0.51 |
| mlp64 | double, λ = 0.01 | 0.1599; 0.05; 0.05 | 0.2639; 0.06; 0.08 | 0.3656; 0.07; 0.12 |
| mlp512 | double softmax | 0.4193; 0.61; 0.84 | 0.6981; 0.84; 1.17 | 0.8859; 0.89; 1.24 |
| mlp512 | curl-free | 0.4239; 0.78; 0.76 | 0.7121; 0.98; 1.06 | 0.9031; 1.02; 1.06 |
| mlp512 | double, λ = 0.01 | 0.3477; 0.11; 0.20 | 0.6303; 0.13; 0.29 | 0.8801; 0.13; 0.38 |

## fmnist

| generator | field | residual E‖V‖² / var | MSD slope: 10-100 / 100-1k / 1k-10k it. | decorrelation r(10,000) | spin at 1,000 it.: consistency; cross-val. rate (rad / 1k it.) | EMA 0.9999 spread: weights / outputs | FD: live (lag-matched) → weight EMA → output EMA | averaging effect on FD (weight EMA − lag-matched) | motion; spin; averaging |
|---|---|---|---|---|---|---|---|---|---|
| affine | double softmax | 0.1075 | 1.28 / 1.03 / 1.61 ± 0.03 | 0.300 | +0.96 (min +0.92); +0.093 ± +0.009 | 0.832 / 0.832 | 139.7 → 182.8 → 182.9 | +43.2 ± +5.9 (+31%) | ballistic; spin; harm |
| affine | curl-free | 0.0615 | 1.22 / 0.72 / 0.92 ± 0.12 | 0.023 | +0.08 (min +0.01); +0.006 ± +0.027 | 0.987 / 0.987 | 247.5 → 250.6 → 250.6 | +3.0 ± +2.9 (+1%) | diffusive; no spin; neutral |
| affine | double, λ = 0.01 | 0.1048 | 1.26 / 0.76 / 0.44 ± 0.05 | 0.010 | +0.31 (min +0.18); +0.048 ± +0.053 | 0.997 / 0.997 | 140.8 → 141.7 → 141.7 | +0.8 ± +0.9 (+1%) | diffusive; no spin; neutral |
| mlp16 | double softmax | 0.0436 | 0.41 / 0.66 / 1.11 ± 0.21 | 0.216 | +0.69 (min +0.53); +0.045 ± +0.066 | 0.996 / 0.901 | 72.9 → 74.9 → 97.0 | +2.0 ± +3.3 (+3%) | diffusive; spin; neutral |
| mlp16 | curl-free | 896555746.3127 | 1.14 / 0.93 / 0.98 ± 0.68 | 0.144 | -0.14 (min -0.36); -0.004 ± +0.017 | 1.015 / 1.015 | 295.3 → 295.1 → 311.9 | -0.2 ± +22.8 (-0%) | diffusive; no spin; neutral |
| mlp16 | double, λ = 0.01 | 0.0499 | 0.40 / 0.55 / 0.73 ± 0.36 | 0.060 | +0.41 (min -0.04); +0.016 ± +0.044 | 1.001 / 0.978 | 67.9 → 68.2 → 73.8 | +0.3 ± +2.0 (+1%) | diffusive; no spin; neutral |
| mlp64 | double softmax | 0.0528 | 0.79 / 0.76 / 0.87 ± 0.17 | 0.462 | +0.85 (min +0.80); +0.067 ± +0.040 | 0.985 / 0.771 | 47.1 → 49.7 → 110.5 | +2.7 ± +4.4 (+6%) | diffusive; spin; harm |
| mlp64 | curl-free | 78049843.2009 | 1.17 / 0.89 / 0.90 ± 0.52 | 0.242 | -0.05 (min -0.15); -0.005 ± +0.020 | 1.070 / 1.046 | 609.7 → 631.8 → 665.1 | +22.2 ± +70.9 (+4%) | diffusive; no spin; neutral |
| mlp64 | double, λ = 0.01 | 0.0553 | 0.63 / 0.59 / 0.50 ± 0.03 | 0.081 | +0.26 (min +0.04); +0.014 ± +0.017 | 0.996 / 0.965 | 48.3 → 47.8 → 54.4 | -0.4 ± +1.7 (-1%) | diffusive; no spin; neutral |
| mlp512 | double softmax | 0.0500 | 1.00 / 0.64 / 0.55 ± 0.09 | 0.744 | +0.75 (min +0.67); +0.081 ± +0.049 | 0.993 / 0.657 | 45.5 → 46.7 → 151.2 | +1.2 ± +9.2 (+3%) | diffusive; spin; neutral |
| mlp512 | curl-free | 0.0354 | 1.07 / 0.69 / 0.33 ± 0.08 | 0.721 | +0.13 (min -0.02); +0.007 ± +0.028 | 0.914 / 0.699 | 47.5 → 50.9 → 118.0 | +3.5 ± +5.9 (+7%) | bounded; no spin; harm |
| mlp512 | double, λ = 0.01 | 0.0529 | 0.81 / 0.56 / 0.32 ± 0.04 | 0.141 | +0.21 (min +0.15); +0.020 ± +0.026 | 1.001 / 0.929 | 47.0 → 45.0 → 60.3 | -2.0 ± +0.9 (-4%) | bounded; no spin; helps |
| mlp2048 | double softmax | 0.0433 | 0.93 / 0.50 / 0.35 ± 0.10 | 0.943 | +0.84 (min +0.70); +0.156 ± +0.158 | 0.897 / 0.469 | 45.7 → 84.9 → 263.1 | +39.2 ± +20.4 (+86%) | bounded; spin; harm |
| mlp2048 | curl-free | 0.0281 | 0.99 / 0.56 / 0.23 ± 0.08 | 0.824 | -0.15 (min -0.33); -0.032 ± +0.131 | 0.709 / 0.485 | 47.1 → 55.5 → 174.1 | +8.4 ± +3.2 (+18%) | bounded; no spin; harm |
| mlp2048 | double, λ = 0.01 | 0.0265 | 0.01 / 0.03 / 0.11 ± 0.04 | 0.694 | +0.01 (min -0.14); -0.006 ± +0.063 | 0.985 / 0.944 | 48.3 → 51.1 → 59.6 | +2.8 ± +1.7 (+6%) | bounded; no spin; harm |

Secondary (means over seeds): MMD² and latent W2 of live (lag-matched) → weight EMA → output EMA at decay 0.9999; field rotation share; for the affine generator, C6's input-space rotation.

| generator | field | MMD² ×1e3 | latent W2 | class KL | field rotation share | affine: net rate; coherence |
|---|---|---|---|---|---|---|
| affine | double softmax | 16.27 → 46.24 → 46.23 | 2.82 → 2.71 → 2.71 | 0.087 → 0.152 → 0.152 | 0.442 | 0.160; 0.37 |
| affine | curl-free | 100.68 → 102.06 → 102.07 | 3.57 → 3.56 → 3.56 | 0.460 → 0.465 → 0.466 | 0.000 | 0.033; 0.10 |
| affine | double, λ = 0.01 | 15.36 → 15.64 → 15.64 | 2.82 → 2.82 → 2.82 | 0.090 → 0.092 → 0.092 | 0.433 | 0.007; 0.02 |
| mlp16 | double softmax | 3.87 → 3.93 → 18.94 | 1.66 → 1.65 → 1.72 | 0.047 → 0.046 → 0.072 | 0.313 | — |
| mlp16 | curl-free | 596.34 → 591.18 → 612.05 | 128.59 → 123.05 → 124.57 | 0.627 → 0.628 → 0.649 | 0.000 | — |
| mlp16 | double, λ = 0.01 | 2.90 → 2.73 → 4.53 | 1.64 → 1.63 → 1.63 | 0.038 → 0.038 → 0.043 | 0.342 | — |
| mlp64 | double softmax | 0.62 → 0.85 → 45.13 | 1.55 → 1.55 → 1.84 | 0.014 → 0.018 → 0.061 | 0.352 | — |
| mlp64 | curl-free | 1124.13 → 1130.12 → 1140.23 | 422.13 → 408.05 → 416.32 | 0.624 → 0.665 → 0.703 | 0.000 | — |
| mlp64 | double, λ = 0.01 | 0.99 → 0.35 → 1.43 | 1.68 → 1.66 → 1.68 | 0.015 → 0.014 → 0.017 | 0.364 | — |
| mlp512 | double softmax | 0.87 → 3.93 → 90.73 | 1.64 → 1.62 → 2.01 | 0.014 → 0.014 → 0.089 | 0.339 | — |
| mlp512 | curl-free | 2.03 → 1.56 → 53.74 | 2.30 → 1.56 → 1.94 | 0.017 → 0.020 → 0.071 | 0.000 | — |
| mlp512 | double, λ = 0.01 | 1.57 → 0.55 → 3.30 | 1.76 → 1.65 → 1.76 | 0.013 → 0.011 → 0.019 | 0.355 | — |
| mlp2048 | double softmax | 1.56 → 42.80 → 198.47 | 2.00 → 2.24 → 2.51 | 0.013 → 0.072 → 0.194 | 0.341 | — |
| mlp2048 | curl-free | 4.17 → 6.64 → 112.33 | 3.68 → 1.63 → 2.34 | 0.018 → 0.023 → 0.124 | 0.000 | — |
| mlp2048 | double, λ = 0.01 | 1.47 → 1.15 → 2.36 | 1.71 → 1.57 → 1.67 | 0.015 → 0.017 → 0.019 | 0.367 | — |

### fmnist: weight midpoint vs output midpoint of two late checkpoints

Each cell: decorrelation r of the two maps; FD of the endpoints (mean) / weight midpoint / output midpoint; spread of the weight midpoint / output midpoint over the endpoints'. Means over all pairs at that lag and over seeds.

| generator | field | lag 10,000 | lag 30,000 | lag 50,000 |
|---|---|---|---|---|
| affine | double softmax | 0.30; 139.9 / 157.2 / 157.2; 0.92 / 0.92 | 1.07; 140.0 / 256.1 / 256.1; 0.68 / 0.68 | 0.69; 140.6 / 189.4 / 189.4; 0.81 / 0.81 |
| affine | curl-free | 0.02; 248.2 / 249.6 / 249.6; 0.99 / 0.99 | 0.07; 248.2 / 252.6 / 252.6; 0.98 / 0.98 | 0.11; 248.4 / 254.8 / 254.8; 0.97 / 0.97 |
| affine | double, λ = 0.01 | 0.01; 141.1 / 141.7 / 141.7; 1.00 / 1.00 | 0.01; 141.2 / 141.8 / 141.8; 1.00 / 1.00 | 0.01; 141.6 / 142.0 / 142.0; 1.00 / 1.00 |
| mlp16 | double softmax | 0.20; 73.8 / 74.1 / 85.5; 1.00 / 0.95 | 0.60; 73.7 / 78.9 / 129.0; 0.98 / 0.84 | 0.81; 73.4 / 104.8 / 171.5; 0.94 / 0.77 |
| mlp16 | curl-free | 0.14; 344.3 / 346.3 / 350.8; 0.98 / 0.98 | 0.47; 342.1 / 346.5 / 365.8; 0.92 / 0.93 | 0.69; 330.8 / 335.9 / 365.5; 0.87 / 0.90 |
| mlp16 | double, λ = 0.01 | 0.06; 68.4 / 68.5 / 71.3; 1.00 / 0.99 | 0.14; 68.5 / 69.1 / 77.9; 0.99 / 0.96 | 0.22; 68.9 / 70.6 / 84.6; 0.98 / 0.94 |
| mlp64 | double softmax | 0.47; 48.3 / 48.7 / 85.2; 1.00 / 0.87 | 0.95; 48.3 / 67.2 / 188.3; 0.97 / 0.72 | 0.94; 48.3 / 113.8 / 183.3; 0.94 / 0.73 |
| mlp64 | curl-free | 0.24; 617.3 / 622.7 / 632.1; 0.96 / 0.95 | 0.52; 614.8 / 635.6 / 656.7; 0.90 / 0.88 | 0.61; 602.1 / 639.1 / 667.5; 0.88 / 0.85 |
| mlp64 | double, λ = 0.01 | 0.09; 48.3 / 48.0 / 52.6; 1.00 / 0.98 | 0.12; 48.3 / 48.7 / 55.3; 0.99 / 0.97 | 0.13; 48.6 / 50.3 / 56.3; 0.98 / 0.97 |
| mlp512 | double softmax | 0.74; 46.6 / 47.2 / 119.5; 1.00 / 0.79 | 0.97; 46.6 / 72.1 / 171.8; 0.98 / 0.72 | 0.95; 46.8 / 105.7 / 159.3; 0.95 / 0.72 |
| mlp512 | curl-free | 0.57; 48.8 / 50.7 / 80.9; 0.93 / 0.85 | 0.76; 48.8 / 56.9 / 105.5; 0.90 / 0.79 | 0.84; 49.1 / 66.5 / 122.9; 0.88 / 0.76 |
| mlp512 | double, λ = 0.01 | 0.16; 47.2 / 46.1 / 57.0; 1.00 / 0.96 | 0.18; 47.2 / 48.2 / 58.4; 0.99 / 0.95 | 0.18; 47.3 / 52.2 / 58.0; 0.96 / 0.95 |
| mlp2048 | double softmax | 0.93; 46.5 / 63.4 / 155.5; 0.93 / 0.73 | 0.97; 46.6 / 168.4 / 163.1; 0.86 / 0.72 | 0.97; 47.3 / 243.9 / 158.0; 0.81 / 0.72 |
| mlp2048 | curl-free | 0.84; 47.6 / 54.8 / 104.7; 0.79 / 0.76 | 0.95; 47.7 / 68.6 / 138.2; 0.74 / 0.73 | 0.98; 48.3 / 90.8 / 151.0; 0.66 / 0.73 |
| mlp2048 | double, λ = 0.01 | 0.15; 48.4 / 51.5 / 57.0; 0.98 / 0.96 | 0.19; 48.5 / 55.1 / 60.3; 0.96 / 0.95 | 0.17; 48.6 / 61.2 / 59.4; 0.93 / 0.96 |

### fmnist: uniform averages of the late checkpoints over longer windows

Each cell: FD of the checkpoints (mean) / their uniform weight average / their uniform output average; in brackets, the weight average's FD change over the checkpoints' mean (seed range). Means over seeds.

| generator | field | window 10,000 | window 20,000 | window 50,000 |
|---|---|---|---|---|
| affine | double softmax | 139.8 / 156.1 / 156.1 (+10 to +12%) | 139.7 / 186.7 / 186.7 (+32 to +37%) | 140.0 / 278.7 / 278.7 (+92 to +103%) |
| affine | curl-free | 248.1 / 249.4 / 249.4 (+0 to +1%) | 248.1 / 250.7 / 250.7 (+1 to +1%) | 248.2 / 253.7 / 253.7 (+2 to +3%) |
| affine | double, λ = 0.01 | 141.6 / 142.2 / 142.2 (+0 to +0%) | 141.6 / 142.3 / 142.3 (+0 to +1%) | 141.2 / 142.1 / 142.1 (+1 to +1%) |
| mlp16 | double softmax | 72.9 / 73.6 / 84.9 (+0 to +2%) | 73.1 / 74.3 / 95.2 (+0 to +3%) | 73.7 / 80.7 / 143.3 (+4 to +18%) |
| mlp16 | curl-free | 283.5 / 284.8 / 287.2 (-0 to +1%) | 299.4 / 302.2 / 312.5 (-0 to +1%) | 342.1 / 346.5 / 372.2 (-2 to +2%) |
| mlp16 | double, λ = 0.01 | 67.9 / 68.0 / 70.4 (-0 to +1%) | 67.7 / 68.1 / 72.7 (+0 to +1%) | 68.5 / 69.3 / 80.3 (+0 to +2%) |
| mlp64 | double softmax | 47.7 / 47.8 / 86.3 (-3 to +2%) | 48.2 / 49.6 / 117.7 (-3 to +8%) | 48.3 / 74.0 / 231.4 (+17 to +86%) |
| mlp64 | curl-free | 608.2 / 615.7 / 617.4 (-0 to +2%) | 629.0 / 654.1 / 683.9 (-0 to +6%) | 614.8 / 641.9 / 672.2 (-1 to +5%) |
| mlp64 | double, λ = 0.01 | 47.4 / 47.2 / 51.2 (-1 to +0%) | 47.9 / 47.7 / 54.2 (-1 to +0%) | 48.3 / 48.5 / 57.7 (+0 to +1%) |
| mlp512 | double softmax | 45.0 / 44.5 / 95.7 (-2 to +0%) | 45.8 / 44.9 / 151.0 (-8 to +4%) | 46.6 / 84.5 / 273.4 (+37 to +119%) |
| mlp512 | curl-free | 47.1 / 49.2 / 81.3 (+0 to +7%) | 47.3 / 51.6 / 104.8 (+4 to +15%) | 48.8 / 58.5 / 145.2 (+19 to +20%) |
| mlp512 | double, λ = 0.01 | 47.0 / 45.6 / 55.7 (-4 to -2%) | 47.1 / 45.5 / 59.2 (-5 to -2%) | 47.2 / 48.0 / 63.4 (+1 to +2%) |
| mlp2048 | double softmax | 45.9 / 53.5 / 143.7 (+8 to +28%) | 46.5 / 94.9 / 209.8 (+82 to +125%) | 46.6 / 263.2 / 320.8 (+296 to +632%) |
| mlp2048 | curl-free | 46.8 / 52.5 / 99.8 (+6 to +20%) | 47.8 / 56.6 / 134.9 (+14 to +23%) | 47.7 / 75.7 / 217.9 (+48 to +76%) |
| mlp2048 | double, λ = 0.01 | 48.1 / 47.4 / 55.8 (-2 to -1%) | 48.4 / 51.4 / 60.5 (+2 to +13%) | 48.5 / 58.9 / 65.3 (+18 to +28%) |

### fmnist: weight travel, map travel and nonlinearity between late checkpoints

Cells: relative weight distance ‖θ_b − θ_a‖ / ‖θ_a‖; decorrelation r of the two maps; nonlinearity κ = E‖f(θ_mid)(ε) − ½(f_a + f_b)(ε)‖² / E‖½(f_a − f_b)(ε)‖² (0 for a generator linear in its weights, where the weight average is the output average). Means over pairs at that lag and seeds.

| generator | field | lag 10,000 | lag 30,000 | lag 50,000 |
|---|---|---|---|---|
| affine | double softmax | 0.7664; 0.30; 0.00 | 1.4502; 1.07; 0.00 | 1.1709; 0.69; 0.00 |
| affine | curl-free | 0.2084; 0.02; 0.00 | 0.3536; 0.07; 0.00 | 0.4362; 0.11; 0.00 |
| affine | double, λ = 0.01 | 0.1454; 0.01; 0.00 | 0.1452; 0.01; 0.00 | 0.1287; 0.01; 0.00 |
| mlp16 | double softmax | 0.1505; 0.20; 0.37 | 0.3887; 0.60; 0.82 | 0.5745; 0.81; 1.07 |
| mlp16 | curl-free | 0.1336; 0.14; 0.04 | 0.2828; 0.47; 0.10 | 0.3827; 0.69; 0.16 |
| mlp16 | double, λ = 0.01 | 0.1000; 0.06; 0.17 | 0.2245; 0.14; 0.39 | 0.3378; 0.22; 0.54 |
| mlp64 | double softmax | 0.2305; 0.47; 0.72 | 0.4910; 0.95; 1.27 | 0.6907; 0.94; 1.73 |
| mlp64 | curl-free | 0.2159; 0.24; 0.08 | 0.3732; 0.52; 0.15 | 0.4595; 0.61; 0.23 |
| mlp64 | double, λ = 0.01 | 0.1583; 0.09; 0.25 | 0.2745; 0.12; 0.31 | 0.3857; 0.13; 0.35 |
| mlp512 | double softmax | 0.4044; 0.74; 1.08 | 0.6751; 0.97; 1.48 | 0.8596; 0.95; 1.67 |
| mlp512 | curl-free | 0.4025; 0.57; 0.86 | 0.6687; 0.76; 1.02 | 0.8562; 0.84; 1.09 |
| mlp512 | double, λ = 0.01 | 0.3440; 0.16; 0.43 | 0.6216; 0.18; 0.49 | 0.8708; 0.18; 0.55 |
| mlp2048 | double softmax | 0.3637; 0.93; 1.39 | 0.5897; 0.97; 1.81 | 0.7275; 0.97; 1.83 |
| mlp2048 | curl-free | 0.3380; 0.84; 1.10 | 0.5435; 0.95; 1.25 | 0.6701; 0.98; 1.25 |
| mlp2048 | double, λ = 0.01 | 0.3461; 0.15; 0.57 | 0.5981; 0.19; 0.67 | 0.7454; 0.17; 0.71 |

