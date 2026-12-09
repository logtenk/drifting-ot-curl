Multi-temperature baseline, taus (0.05, 0.1, 0.2), 5 seeds.

| variant | dataset | W2 (late) | MMD² (late) | E‖V‖² (last 100) | transport | E‖J‖²_F |
|---|---|---|---|---|---|---|
| base | bimodal | 0.388 ± 0.163 | 6.5e-03 ± 2.6e-03 | 4.0e-03 ± 1.7e-04 | 5.23 ± 2.33 | 58.0 ± 3.8 |
| base | ring | 0.307 ± 0.060 | 1.1e-02 ± 1.8e-03 | 4.8e-03 ± 1.4e-04 | 4.93 ± 1.65 | 27.0 ± 1.6 |
| base | swissroll | 0.217 ± 0.029 | 2.5e-03 ± 7.7e-04 | 1.0e-02 ± 3.9e-04 | 5.53 ± 1.22 | 21.1 ± 5.9 |

Sampling floors (real vs real):
- bimodal: W2 floor 0.202, MMD² floor -9.3e-04
- ring: W2 floor 0.183, MMD² floor -1.1e-03
- swissroll: W2 floor 0.149, MMD² floor -3.6e-04
