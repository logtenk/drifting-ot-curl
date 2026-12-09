# Reproducing the full study

These are the scripts behind [`docs/RESULTS.md`](../docs/RESULTS.md), as they were run. Only their usage
docstrings were updated for this layout. Run every command from the repository root. Outputs go to
`results/`. Each run is cached as `results/runs/<variant>__<dataset>__s<seed>.{json,npz}`, so an interrupted
sweep resumes where it stopped.

A 2D run takes about a minute on one CPU core; `--workers` runs that many in parallel. The numbers are
reproducible on a given machine, but not bit-identical across CPU types.

## 2D toys: baseline, Experiments A and B

```bash
# 5-seed baseline (results/baseline_final/summary.md)
python experiments/drifting_experiments.py baseline --workers 8

# Experiment A: lambda sweep, annealing, scale-free (kappa) and switch-off variants.
# 13 variants (baseline included) x 3 datasets x 5 seeds
python experiments/drifting_experiments.py sweep a --workers 8

# Experiment B: Heun, Euler step-size control, EMA push/pull (raw and RMS-matched), normalization
# references, EMA-weights control. 19 variants (baseline included) x 3 datasets x 5 seeds
python experiments/drifting_experiments.py sweep b --workers 8

# Low-noise check: batch 1,024, 6,000 iterations (a GPU helps: --device cuda)
python experiments/drifting_experiments.py sweep blong --iters 6000 --datasets ring swissroll --seeds 0 1 2

# Tables and figures: results/exp_a_summary.md, exp_a_transport.png, exp_b_summary.md,
# exp_b_curl_and_damping.png, exp_b_effects.png
python experiments/drifting_experiments.py report all
```

`--only <variant names>` restricts a sweep to some variants (the names are in `A_VARIANTS`, `B_VARIANTS`).

## Extensions: Gaussian ground truth, MNIST, Fashion-MNIST

```bash
# Gaussian targets in d = 2, 8, 32 with a closed-form OT map (results/extensions/gaussian_ot.md)
python experiments/extensions.py gaussian-ot --workers 8

# 16-d autoencoder latents, scored by a separately trained classifier. Needs torchvision; downloads to data/.
python experiments/extensions.py mnist-prep --dataset mnist        # autoencoder + classifier, a few minutes on a GPU
python experiments/extensions.py mnist --dataset mnist --workers 8 --variants \
    base lam1e-03 lam1e-02 lam1e-01 lam1e-03-anneal lam1e-02-anneal lam1e-01-anneal \
    kappa0.1 kappa0.3 kappa1 lam1e-02-stop50 lam1e-01-stop50 heun-eta1 base-emaeval \
    ema-push-m-b0.1 ema-push-m-b0.3 ema-push-m-b0.5 ema-pull-m-b0.1 ema-pull-m-b0.3 ema-pull-m-b0.5

python experiments/extensions.py mnist-prep --dataset fmnist
python experiments/extensions.py mnist --dataset fmnist --workers 8 --variants \
    base lam1e-03 lam1e-02 lam1e-02-anneal lam1e-01 kappa0.1 kappa0.3 kappa1 \
    lam1e-02-stop50 lam1e-01-stop50 heun-eta1 base-emaeval ema-pull-m-b0.1

# Cross-seed map agreement for every task (results/extensions/agreement.md)
python experiments/extensions.py agreement
```

The multi-temperature check that chose the baseline (τ = 0.1 against τ ∈ {0.05, 0.1, 0.2}) ran with an
earlier version of the script. Its outcome is recorded in `docs/PLAN.md`, amendment 2.
