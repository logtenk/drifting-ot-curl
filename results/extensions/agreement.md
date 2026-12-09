# Cross-seed map agreement

Map disagreement: E‖f_s(ε) − f_s'(ε)‖² / the same with one side shuffled (0 = same map, 1 = unrelated), mean over seed pairs. MNIST class agreement: share of 2,000 noise vectors that two seeds decode to the same class (chance = Σ p_c² ≈ 0.10).

| task | variant | map disagreement | class agreement |
|---|---|---|---|
| mnist | base | 0.995 ± 0.056 | 0.101 |
| mnist | lam1e-03 | 0.774 ± 0.031 | 0.211 |
| mnist | lam1e-02 | 0.214 ± 0.010 | 0.563 |
| mnist | lam1e-01 | 0.042 ± 0.002 | 0.762 |
| mnist | lam1e-03-anneal | 0.787 ± 0.026 | 0.212 |
| mnist | lam1e-02-anneal | 0.335 ± 0.027 | 0.508 |
| mnist | lam1e-01-anneal | 0.137 ± 0.010 | 0.660 |
| mnist | kappa0.1 | 0.053 ± 0.001 | 0.760 |
| mnist | kappa0.3 | 0.018 ± 0.000 | 0.831 |
| mnist | kappa1 | 0.000 ± 0.000 | 0.973 |
| mnist | lam1e-02-stop50 | 0.600 ± 0.061 | 0.355 |
| mnist | lam1e-01-stop50 | 0.494 ± 0.036 | 0.421 |
| mnist | heun-eta1 | 0.958 ± 0.010 | 0.099 |
| mnist | base-emaeval | 0.930 ± 0.026 | 0.112 |
| mnist | ema-push-m-b0.1 | 0.964 ± 0.019 |  |
| mnist | ema-push-m-b0.3 | 0.931 ± 0.047 |  |
| mnist | ema-push-m-b0.5 | 1.005 ± 0.033 |  |
| mnist | ema-pull-m-b0.1 | 0.987 ± 0.037 | 0.108 |
| mnist | ema-pull-m-b0.3 | 0.992 ± 0.071 | 0.111 |
| mnist | ema-pull-m-b0.5 | 1.023 ± 0.005 | 0.676 |
| fmnist | base | 0.983 ± 0.050 | 0.105 |
| fmnist | lam1e-03 | 0.820 ± 0.006 | 0.170 |
| fmnist | lam1e-02 | 0.271 ± 0.020 | 0.492 |
| fmnist | lam1e-01 | 0.051 ± 0.005 | 0.726 |
| fmnist | lam1e-02-anneal | 0.358 ± 0.019 | 0.442 |
| fmnist | kappa0.1 | 0.089 ± 0.002 | 0.687 |
| fmnist | kappa0.3 | 0.034 ± 0.002 | 0.768 |
| fmnist | kappa1 | 0.000 ± 0.000 | 0.969 |
| fmnist | lam1e-02-stop50 | 0.661 ± 0.067 | 0.269 |
| fmnist | lam1e-01-stop50 | 0.484 ± 0.042 | 0.375 |
| fmnist | heun-eta1 | 0.942 ± 0.012 | 0.126 |
| fmnist | base-emaeval | 0.990 ± 0.045 | 0.104 |
| fmnist | ema-pull-m-b0.1 | 0.888 ± 0.069 | 0.148 |
| gauss2 | base | 0.734 ± 0.258 |  |
| gauss2 | lam1e-03 | 0.640 ± 0.380 |  |
| gauss2 | lam1e-02 | 0.012 ± 0.002 |  |
| gauss2 | lam1e-01 | 0.004 ± 0.002 |  |
| gauss2 | lam1e-02-anneal | 0.050 ± 0.024 |  |
| gauss2 | lam1e-01-anneal | 0.057 ± 0.034 |  |
| gauss2 | kappa0.1 | 0.319 ± 0.218 |  |
| gauss2 | kappa0.3 | 0.006 ± 0.000 |  |
| gauss2 | kappa1 | 0.000 ± 0.000 |  |
| gauss2 | lam1e-02-stop50 | 0.308 ± 0.192 |  |
| gauss2 | lam1e-01-stop50 | 0.437 ± 0.228 |  |
| gauss8 | base | 0.914 ± 0.081 |  |
| gauss8 | lam1e-03 | 0.311 ± 0.121 |  |
| gauss8 | lam1e-02 | 0.071 ± 0.022 |  |
| gauss8 | lam1e-01 | 0.013 ± 0.001 |  |
| gauss8 | lam1e-02-anneal | 0.206 ± 0.029 |  |
| gauss8 | lam1e-01-anneal | 0.087 ± 0.026 |  |
| gauss8 | kappa0.1 | 0.027 ± 0.001 |  |
| gauss8 | kappa0.3 | 0.009 ± 0.001 |  |
| gauss8 | kappa1 | 0.000 ± 0.000 |  |
| gauss8 | lam1e-02-stop50 | 0.677 ± 0.112 |  |
| gauss8 | lam1e-01-stop50 | 0.798 ± 0.088 |  |
| gauss32 | base | 0.996 ± 0.048 |  |
| gauss32 | lam1e-03 | 0.823 ± 0.050 |  |
| gauss32 | lam1e-02 | 0.168 ± 0.008 |  |
| gauss32 | lam1e-01 | 0.029 ± 0.001 |  |
| gauss32 | lam1e-02-anneal | 0.310 ± 0.006 |  |
| gauss32 | lam1e-01-anneal | 0.102 ± 0.011 |  |
| gauss32 | kappa0.1 | 0.038 ± 0.003 |  |
| gauss32 | kappa0.3 | 0.013 ± 0.001 |  |
| gauss32 | kappa1 | 0.000 ± 0.000 |  |
| gauss32 | lam1e-02-stop50 | 0.696 ± 0.043 |  |
| gauss32 | lam1e-01-stop50 | 0.640 ± 0.045 |  |
