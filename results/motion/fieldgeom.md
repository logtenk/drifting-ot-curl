## Where the curl lives: 2-D sets vs 16-D latents

200 query points from the generated distribution; frozen batches of 1024 generated and 1024 data points. Per point: rotation share ||skew J|| / ||sym J||, the share of the curl in its strongest plane, and the effective number of planes. Across points: alignment (mean |cos| between two points' skew matrices), signed agreement (mean cos), and coherence ||mean skew|| / mean ||skew||. Noise floor for coherence about 0.07.

| data | generated | field | d | rotation share | top plane | planes (eff.) | alignment | signed | coherence |
|---|---|---|---|---|---|---|---|---|---|
| pinwheel | matched Gaussian | double | 2 | 0.086 | 1.00 | 1.00 | 1.000 | +0.005 | 0.030 |
| pinwheel | matched Gaussian | row | 2 | 0.114 | 1.00 | 1.00 | 1.000 | +0.005 | 0.127 |
| pinwheel | blurred data | double | 2 | 0.162 | 1.00 | 1.00 | 1.000 | +0.009 | 0.090 |
| pinwheel | blurred data | row | 2 | 0.132 | 1.00 | 1.00 | 1.000 | -0.001 | 0.172 |
| pinwheel-mirror | matched Gaussian | double | 2 | 0.080 | 1.00 | 1.00 | 1.000 | +0.012 | 0.004 |
| pinwheel-mirror | matched Gaussian | row | 2 | 0.110 | 1.00 | 1.00 | 1.000 | -0.003 | 0.083 |
| pinwheel-mirror | blurred data | double | 2 | 0.185 | 1.00 | 1.00 | 1.000 | -0.005 | 0.094 |
| pinwheel-mirror | blurred data | row | 2 | 0.124 | 1.00 | 1.00 | 1.000 | -0.003 | 0.071 |
| ring | matched Gaussian | double | 2 | 0.073 | 1.00 | 1.00 | 1.000 | -0.005 | 0.128 |
| ring | matched Gaussian | row | 2 | 0.108 | 1.00 | 1.00 | 1.000 | +0.003 | 0.049 |
| ring | blurred data | double | 2 | 0.129 | 1.00 | 1.00 | 1.000 | -0.001 | 0.106 |
| ring | blurred data | row | 2 | 0.100 | 1.00 | 1.00 | 1.000 | +0.028 | 0.197 |
| swissroll | matched Gaussian | double | 2 | 0.087 | 1.00 | 1.00 | 1.000 | -0.005 | 0.040 |
| swissroll | matched Gaussian | row | 2 | 0.137 | 1.00 | 1.00 | 1.000 | -0.005 | 0.081 |
| swissroll | blurred data | double | 2 | 0.170 | 1.00 | 1.00 | 1.000 | +0.005 | 0.084 |
| swissroll | blurred data | row | 2 | 0.141 | 1.00 | 1.00 | 1.000 | -0.005 | 0.009 |
| mnist | matched Gaussian | double | 16 | 0.513 | 0.99 | 1.01 | 0.072 | +0.001 | 0.107 |
| mnist | matched Gaussian | row | 16 | 0.046 | 0.93 | 1.16 | 0.073 | +0.000 | 0.079 |
| mnist | blurred data | double | 16 | 0.477 | 1.00 | 1.01 | 0.067 | -0.000 | 0.093 |
| mnist | blurred data | row | 16 | 0.082 | 0.96 | 1.08 | 0.070 | +0.000 | 0.080 |
| mnist | C7 mlp16, trained | double | 16 | 0.384 | 0.99 | 1.02 | 0.077 | +0.001 | 0.103 |
| mnist | C7 mlp16, trained | row | 16 | 0.061 | 0.94 | 1.14 | 0.079 | +0.000 | 0.079 |
| mnist | C7 affine, trained | double | 16 | 0.474 | 0.99 | 1.01 | 0.070 | +0.001 | 0.104 |
| mnist | C7 affine, trained | row | 16 | 0.050 | 0.94 | 1.14 | 0.076 | +0.001 | 0.091 |
| fmnist | matched Gaussian | double | 16 | 0.502 | 1.00 | 1.01 | 0.081 | +0.001 | 0.113 |
| fmnist | matched Gaussian | row | 16 | 0.055 | 0.95 | 1.10 | 0.087 | -0.002 | 0.067 |
| fmnist | blurred data | double | 16 | 0.485 | 1.00 | 1.01 | 0.067 | +0.000 | 0.082 |
| fmnist | blurred data | row | 16 | 0.060 | 0.96 | 1.08 | 0.070 | +0.000 | 0.092 |
| fmnist | C7 mlp16, trained | double | 16 | 0.354 | 0.99 | 1.02 | 0.086 | +0.001 | 0.082 |
| fmnist | C7 mlp16, trained | row | 16 | 0.076 | 0.94 | 1.14 | 0.090 | +0.000 | 0.076 |
| fmnist | C7 affine, trained | double | 16 | 0.477 | 1.00 | 1.01 | 0.086 | +0.002 | 0.102 |
| fmnist | C7 affine, trained | row | 16 | 0.070 | 0.93 | 1.15 | 0.096 | +0.001 | 0.084 |
| random planes | — | — | 2 | 0.344 | 1.00 | 1.00 | 1.000 | -0.000 | 0.095 |
| random planes | — | — | 16 | 1.758 | 1.00 | 1.00 | 0.066 | -0.001 | 0.066 |
