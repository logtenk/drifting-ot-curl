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

## Experiment C: when does the curl make samples circulate?

```bash
# C1-C4: field-level push, affine toy (incl. 60,000-iteration EMA runs), rigid template, MLP tilt test.
# About 200 runs; the 60,000-iteration runs take about 7 minutes each on one core.
python experiments/curl_toys.py sweep --workers 32
python experiments/curl_toys.py report        # results/curl/summary.md, results/curl/curl_toys.png

# C5: seven fixes for the shrinking weight average (35 runs of 60,000 iterations), then its report
python experiments/curl_toys.py mitigate --workers 32   # results/curl/ema_mitigation.{md,png}

# C6: the same question on the 16-d MNIST latents (12 runs of 60,000 iterations; needs mnist-prep)
python experiments/curl_toys.py latent --workers 12      # results/curl/latent.{md,png}

# Data for the explainer page (re-runs two 60,000-iteration toys with weight snapshots)
python experiments/curl_toys.py viz && python experiments/curl_toys.py viz-c5
cp results/curl/viz.json results/curl/explainer/
```

`--smoke` on `sweep` and `mitigate` runs tiny versions into `results/curl_smoke/`, to check the code.

## C7: late map motion, hidden spin and long weight averages on the 16-d latents

Needs the autoencoder latents from `extensions.py mnist-prep`, for both data sets. Each `run` is 36 runs of
100,000 iterations (4 generators × 3 fields × 3 seeds); with 32 workers on a 32-vCPU machine, MNIST took
about an hour. The width-2048 runs took about 100 minutes on one small GPU. Runs, checkpoints and probe
trajectories are cached in `results/motion/runs/`.

```bash
python experiments/map_motion.py run --task mnist --workers 32       # training, motion, spin, averages
python experiments/map_motion.py connect --task mnist --workers 32   # weight vs output midpoints of checkpoints
python experiments/map_motion.py run --task fmnist --workers 32
python experiments/map_motion.py connect --task fmnist --workers 32

# Follow-up: width 2048 on Fashion-MNIST, on a GPU (evaluations still on the CPU)
C7_DEVICE=cuda python experiments/map_motion.py run --task fmnist --gens mlp2048 --workers 9
python experiments/map_motion.py connect --task fmnist --workers 9

python experiments/map_motion.py longavg --workers 32    # uniform weight averages over 10k-50k windows
python experiments/map_motion.py fieldgeom               # where the curl lives (results/motion/fieldgeom.md)
python experiments/map_motion.py torque                  # C1's push on a free plane, in 16-d (torque.md)
python experiments/map_motion.py pullback --points 10    # the feature-space identity (pullback.json)
python experiments/map_motion.py report                  # results/motion/summary.md, motion.png, motion_samples.png
python experiments/map_motion.py overview                # the README's figures (overview, mnist_vs_fmnist, overview_samples)
```

`--smoke` on `run`, `connect` and `longavg` runs tiny versions into `results/motion_smoke/`.

The multi-temperature check that chose the baseline (τ = 0.1 against τ ∈ {0.05, 0.1, 0.2}) ran with an
earlier version of the script. Its outcome is recorded in `docs/PLAN.md`, amendment 2.
