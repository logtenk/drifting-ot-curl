# Results: regularizing and stabilizing Drifting Models

Proposal: [`proposal.md`](proposal.md). Metrics, controls and decision rules were fixed in [`PLAN.md`](PLAN.md)
before the intervention runs; its "Amendments" list every later change and why. Code:
`experiments/drifting_experiments.py` (baseline, Experiments A and B) and `experiments/extensions.py`
(Gaussian ground truth, MNIST, Fashion-MNIST). File paths below are relative to the repository root.

## Verdict

**Experiment A (transport-cost penalty): it works as the proposal hypothesized, and it is worth testing
on image latents, with λ tuned per dataset.**
- **Drift fixes the distribution, not the map.** Baseline generators learn maps far from optimal transport:
  77–87% of the transport on the ring and swiss roll is unnecessary, and on a 32-d Gaussian the map is 5×
  as far from the true OT map as that map is from the identity. Different seeds learn unrelated maps: two
  MNIST seeds decode the same noise to the same digit 10% of the time, which is chance.
- **A small quadratic penalty selects the OT map.**
  - On the toys, λ = 0.01 cuts the OT gap to 0.02–0.17 at no fit cost.
  - Against the closed-form Gaussian OT map, the error drops 10–25×.
  - On MNIST and Fashion-MNIST latents, the map becomes nearly OT and smoother (E‖J‖²_F −37 to −40%), with
    straighter interpolations, and seeds agree on about half of the digits.
- **The cost depends on the dataset.** At λ = 0.01 it is not significant on the 2D toys (5 seeds) or on
  MNIST, where FD is +4.1 but the 95% interval is ±13 with 3 seeds. It is small but real on Fashion-MNIST
  (FD +5%) and on a Gaussian with a large transport cost.
  - Annealing λ to 0 over the last 20% is the best compromise found.
  - Switching λ off halfway restores the fit but gives back much of the OT gain.
  - A scale-free, drift-matched penalty is worse.
  - So λ is a real knob: set it per dataset at matched fit (1e-3 to 1e-2 here).
- **Side benefit: it also stops the samples' late-training wandering** (late paths −26 to −36% at λ = 0.01),
  which drift alone never removes, because the map is not pinned down.
- **Worth scaling?** Yes, as a cheap regularizer when the map itself matters: interpolation, editing,
  reproducibility across retrains, or distillation, judged at matched FD. It is *not* a way to better samples:
  it does not lower FD.

**Experiment B (curl and damping): the premise is half right, and the remedies are not worth scaling.**
- **The curl is real.** The double-softmax field is non-conservative: curl is 25–50% of the divergence where
  the samples are.
- **It does not cause limit cycles.** Late sample motion circulates *less* than a random walk with the same
  steps, at batch 256 and at batch 1,024. A generator trained with an exactly curl-free field moves the same
  way late in training.
- **Neither proposed damper helps.**
  - Heun damping has no measurable effect.
  - The proposal's EMA formula is anti-damping and diverged in every run.
  - Flipped to pull toward the EMA, a small β reduces late jitter at equal fit. But plain EMA weights, a
    standard trick, give the same or better fit.
- **Recommendation: don't scale B.** Evaluate EMA weights, and if late-stage stability matters, use the
  transport penalty from Experiment A, which is the better stabilizer.

## Setup

- **Generator.** 4-layer SiLU MLP (hidden 256), AdamW (lr 1e-3, weight decay 0.01), 2,000 iterations,
  N = N_pos = 256. The generated batch is its own negatives, with self pairs masked.
- **Drift.** The proposal's double-softmax field with a Laplacian kernel, summed over τ ∈ {0.05, 0.1, 0.2}.
  Multi-temperature replaced τ = 0.1 after a 3-seed check: clearly better on the ring, tied on the others
  (PLAN.md amendment 2).
- **Data.** Bimodal (two Gaussians at (±2, 0), std 0.3), 8-Gaussian ring (radius 2, std 0.1), and swiss
  roll (scaled by 1/5, noise 0.1). These scales are my choice, since the proposal doesn't fix them.
- **Seeds and pairing.** 5 seeds per variant, paired: within a seed, every variant starts from the same
  weights and sees the same noise and data batches. Effects are paired differences against the baseline of
  the same seed, with 95% t intervals.
- **Evaluation.** 2,000 fixed noise points and 2,000 real points per dataset, shared by all runs.
  - Fit: W2 (exact optimal assignment) and MMD², averaged over iterations 1,600–2,000 (amendment 1).
  - Sampling floor (two independent real sets): W2 0.202 / 0.183 / 0.149 (bimodal / ring / swiss roll).

## Baseline (5 seeds)

| dataset | W2 (late) | W2 floor | MMD² (late) | E‖V‖² (last 100 it) | transport E‖f(ε) − ε‖² | E‖J‖²_F |
|---|---|---|---|---|---|---|
| bimodal | 0.388 ± 0.163 | 0.202 | 6.5e-03 ± 2.6e-03 | 4.0e-03 | 5.23 ± 2.33 | 58.0 ± 3.8 |
| ring | 0.307 ± 0.060 | 0.183 | 1.1e-02 ± 1.8e-03 | 4.8e-03 | 4.93 ± 1.65 | 27.0 ± 1.6 |
| swissroll | 0.217 ± 0.029 | 0.149 | 2.5e-03 ± 7.7e-04 | 1.0e-02 | 5.53 ± 1.22 | 21.1 ± 5.9 |

Bimodal W2 mostly measures the 1–2% split of mass between the two modes. In one baseline run, the W2 within
each mode was 0.16 against 0.41 overall. So bimodal W2 differences below about 0.1 are noise; MMD² is the
steadier fit measure there.

## Experiment A: transport-cost penalty

Full tables: `results/exp_a_summary.md`. Figure: `results/exp_a_transport.png`.

**Drift alone leaves the map arbitrary.** The baseline fits each dataset, but the map it learns is far
from optimal transport:
- On the ring and swiss roll, 77–87% of its transport cost is unnecessary: the "OT gap", relative to its own
  outputs.
- It moves the noise 2.5–8.5× farther than the cheapest map onto the data would.
- Its seeds learn unrelated maps. Cross-seed disagreement is 0.88–1.14 on the 2D sets, where 0 = the same map
  and 1 = unrelated maps (the shuffle-based normalization lets it exceed 1).

**λ = 0.01 picks out (nearly) the OT map without costing fit.** Paired differences against λ = 0
(5 seeds; * = 95% interval excludes 0):

| | bimodal | ring | swiss roll |
|---|---|---|---|
| OT gap / transport | 0.52 → **0.02*** | 0.78 → **0.07*** | 0.87 → **0.17*** |
| transport / OT cost noise→data (1 = optimal) | 2.54 → 0.95* | 5.32 → 0.99* | 8.49 → 1.08* |
| map asymmetry (0 for a Brenier map) | 1.02 → 0.01* | 1.03 → 0.05* | 1.04 → 0.30* |
| E‖∂f/∂ε‖²_F | 58.0 → 37.1* | 27.0 → 24.1 | 21.1 → 8.3* |
| crossings of 100 arrows (exact OT plan: 118 / 54 / 36) | 677 → 94 | 709 → 126* | 1185 → 43* |
| cross-seed map disagreement (0 = same map; exploratory) | 1.14 → 0.03 | 0.93 → 0.04 | 0.88 → 0.02 |
| W2, late (lower = better) | 0.388 → 0.260 | 0.307 → 0.260* | 0.217 → 0.212 |
| MMD², late | 6.5e-3 → 7.3e-3 | 1.1e-2 → 8.9e-3 | 2.5e-3 → 3.0e-3 |

The OT gap falls on all three datasets, and fit is no worse: W2 is slightly better, and the MMD² changes are
within noise. λ = 0.01 is therefore the largest value that passes the pre-registered rule.

**The sweep shows a clear trade-off.**
- λ = 1e-4 does nothing measurable.
- λ = 1e-3 helps on bimodal and ring but not the swiss roll.
- λ = 0.1 gives an almost exact OT map (gap ≤ 0.007) but fits clearly worse: W2 +0.16 to +0.50*. Its
  transport falls *below* the OT cost (ratio 0.33–0.49), which means mass is not reaching the data.
- Annealing λ to 0 over the last 20% recovers part of the λ = 0.1 fit (W2 +0.06 to +0.23) and keeps most of
  its OT gain. At λ = 0.01, annealing changes little.

## Experiment A beyond the toy sets

**Gaussian targets with a known OT map** (`results/extensions/gaussian_ot.md`; 3 seeds, 3,000 iterations).
For N(0, I) → N(m, S), the OT map is T*(ε) = m + S^½ε. That makes it possible to measure the distance to
the true OT map directly, instead of through a proxy.

| | d = 2 | d = 8 | d = 32 |
|---|---|---|---|
| ‖f − T*‖² / ‖T* − id‖², base | 1.61 | 3.37 | 5.02 |
| … λ = 0.01 | 0.07 | 0.14* | 0.45* |
| … λ = 0.01, annealed | 0.07 | 0.21* | 0.64* |
| Bures W2 (mean and covariance fit), base → λ = 0.01 → annealed | 0.19 → 0.42* → 0.20 | 0.29 → 0.27 → 0.26 | 1.68 → 0.63* → 0.62* |
| cross-seed map disagreement, base → λ = 0.01 | 0.73 → 0.01 | 0.91 → 0.07 | 1.00 → 0.17 |

What the table shows:
- **The drift-only map gets worse with dimension.** At d = 32 it is 5× as far from T* as T* is from the
  identity.
- **The penalty moves the map to T* in every dimension.**
- **Too much penalty pulls the map toward the identity.** The error rises again at λ = 0.1 (0.53 at d = 2),
  so the distance to T* is U-shaped in λ.
- **The fit cost depends on the problem.** λ = 0.01 hurt the d = 2 Gaussian (Bures 0.19 → 0.42), whose
  transport cost (4.9) is 2.5–7.5× that of the toy sets. It made no difference at d = 8, and at d = 32 it
  improved the mean and covariance fit. So λ has to be set relative to the scale of the transport.
- **Annealing repairs the d = 2 mean and covariance** (Bures 0.20) and keeps the map near T* (0.07). Empirical
  W2 there still lags (0.44 vs 0.34), so annealing does not fully restore the shape.
- **Empirical W2 cannot be used at d = 32.** There, the baseline scores *below* the real-vs-real floor
  (4.22 vs 4.54).

**MNIST, 16-d autoencoder latent** (`results/extensions/mnist.md`; 3 seeds, 4,000 iterations, 512-wide MLP).
- **Scoring.** Fréchet distance (FD) in the features of a separately trained classifier (98.7% test accuracy).
  Reference points: real training images 3.8, the autoencoder's own reconstructions 26.1 (the best this
  decoder allows). The baseline scores 54.5 ± 2.4.

| | FD | latent W2 | OT gap | E‖J‖²_F | interp. detour | cross-seed class agreement (chance 0.10) |
|---|---|---|---|---|---|---|
| base | 54.5 | 2.225 | 0.64 | 51.6 | 2.89 | 0.10 |
| λ = 1e-3 | 52.5 (−2.0*) | 2.229 | 0.45* | 45.6 | 2.71 | 0.21 |
| λ = 1e-3 annealed | 51.2 (−3.2*) | 2.231 | 0.47* | 46.3 | 2.73 | 0.21 |
| λ = 0.01 | 58.5 (+4.1) | 2.228 | 0.02* | 32.6* | 2.46* | 0.56 |
| λ = 0.01 annealed | 55.0 (+0.5) | 2.216 | 0.10* | 37.2* | 2.57 | 0.51 |
| λ = 0.1 | 99.1 (+44.6*) | 2.612* | 0.00* | 24.5* | 2.38* | 0.76 |

The result carries over to real image latents:
- **λ = 0.01 makes the map almost exactly OT.** FD and latent fit stay within noise, and the map gets smoother
  (E‖J‖²_F −37%) with shorter interpolation detours.
- **The map stops depending on the seed.** Two baseline seeds decode the same noise to the same digit only
  10% of the time, which is exactly chance. With λ = 0.01 they agree 56% of the time (see
  `results/extensions/mnist_samples.png`).
- **Annealing keeps FD level (+0.5)** and keeps most of the OT gain.
- **λ = 1e-3 slightly improves FD.**

**Fashion-MNIST, same pipeline** (`results/extensions/fmnist.md`; 3 seeds).
- **Scoring.** The classifier scores 90.7% on the test set and 82.8% on autoencoder reconstructions. FD
  reference points: real training images 1.1, autoencoder reconstructions 43.2. The baseline scores 49.1, so it
  is close to what this decoder allows.

| | FD | latent W2 | OT gap | E‖J‖²_F | interp. detour | cross-seed class agreement |
|---|---|---|---|---|---|---|
| base | 49.1 | 1.664 | 0.57 | 82.9 | 2.45 | 0.10 |
| λ = 1e-3 | +0.4 | +0.005 | 0.51 | −2.3 | −0.12 | 0.17 |
| λ = 0.01 | **+2.4*** | **+0.105*** | 0.11 | −33.0* | −0.41* | 0.49 |
| λ = 0.01 annealed | +1.9* | +0.064* | 0.21 | −22.5* | −0.35* | 0.44 |
| λ = 0.1 | +19.2* | +0.93* | 0.00 | −46.2* | −0.36* | 0.73 |

The geometry effects repeat: a near-OT map, about 5× better cross-seed agreement, a smoother map and
straighter interpolations. But here λ = 0.01 costs a small, real amount of fit (FD +5%, latent W2 +6%),
and annealing over the last 20% only halves that cost.

### Choosing λ: annealing, switching off, and a scale-free form (exploratory)

Since a fixed λ's fit cost depends on the transport scale, three remedies were tried. The 2D sets used 5
seeds; the others 3. Each cell gives the OT gap (or the distance to T*) and then the fit; Δ is against the
baseline (* = 95% interval excludes 0).

| | 2D: OT gap (bim / ring / swiss); Δ W2 | Gaussian d = 2: map error; Bures W2 | MNIST: OT gap; Δ FD; class agreement | Fashion: OT gap; Δ FD; Δ latent W2 |
|---|---|---|---|---|
| baseline | 0.52 / 0.78 / 0.87 | 1.61; 0.19 | 0.64; —; 0.10 | 0.57; —; — |
| λ = 0.01, constant | 0.02 / 0.07 / 0.17; −0.13 / −0.05* / −0.01 | 0.07; 0.42* | 0.02; +4.1; 0.56 | 0.11; +2.4*; +0.105* |
| λ = 0.01, annealed over the last 20% | 0.05 / 0.11 / 0.23; −0.11 / −0.05* / −0.01 | 0.07; 0.20 | 0.10; +0.5; 0.51 | 0.21; +1.9*; +0.064* |
| λ = 0.01 for the first half, then 0 | 0.07 / 0.16 / 0.46; −0.11 / −0.03 / −0.01 | 0.28; 0.28 | 0.35; −1.2; 0.36 | 0.44; +2.4; +0.014 |
| λ = 0.1 for the first half, then 0 | 0.21 / 0.18 / 0.31; −0.13 / −0.03 / −0.02 | 0.71; 0.20 | 0.23; −1.6; 0.42 | 0.31; +1.8; +0.042 |
| scale-free, κ = 0.1 | 0.14 / 0.26 / 0.48; −0.09 / +0.05* / +0.04 | 0.44; 0.45 | 0.00; +31*; 0.76 | 0.00; +5.2*; +0.57* |
| scale-free, κ = 0.3 | 0.02 / 0.03 / 0.01; −0.14 / −0.02 / +0.16* | 0.37; 1.33* | 0.00; +92*; 0.83 | 0.00; +30*; +1.09* |

- **Annealing over the last 20% is the best compromise.** It keeps most of the OT gain and removes or halves
  the fit cost.
- **Switching λ off halfway gives the fit back completely, but also much of the OT-ness.** Left to itself for
  1,000–2,000 iterations, the drift lets the map wander away from OT again. It is free to: any map with the
  right output distribution is equally good to it.
- **The scale-free form** (a target shift of κ × the drift's RMS in the penalty's direction) **is worse.** With
  a fixed λ, the bias settles where the drift's restoring force balances the penalty. Here the penalty grows
  with the drift, so no such balance exists: κ = 1 collapses the map to the identity, and even κ = 0.1 costs a
  lot of FD.
- **In practice:** pick λ per dataset at matched fit, anneal it at the end, and keep it on for as long as the
  map's geometry matters.

## Experiment B: curl diagnostics and damping

Full tables: `results/exp_b_summary.md`. Figures: `results/exp_b_curl_and_damping.png` and
`results/exp_b_effects.png`.

### Phase 1: the curl exists

The field one more sample would feel is measured for the batch state of the base runs, at iterations 100,
500 and 1,500. It is compared across three normalizations of the *same* state. The ratio is
RMS(curl)/RMS(div) at 1,000 fresh generated samples, with exact autograd derivatives; mean over 5 seeds.

| | double softmax (baseline) | row softmax only | unnormalized kernel |
|---|---|---|---|
| bimodal | 0.25–0.27 | 0.23–0.24 | 0 (exactly) |
| ring | 0.35 → 0.44 → 0.49 | 0.16–0.20 | 0 |
| swiss roll | 0.27 → 0.29 → 0.30 | 0.15–0.17 | 0 |

The proposal's premise holds. The double softmax makes V non-conservative: curl is a quarter to a half of
the divergence where the samples are, and on the ring it grows during training. The row softmax alone
gives about half as much. The unnormalized field is curl-free to machine precision (about 1e-18), which
checks the diagnostic.

Two departures from the proposal's recipe:
- **Exact derivatives instead of finite differences.** On a 40×40 grid the spacing (≈ 0.15) is coarser than
  τ = 0.05, so finite differences would be under-resolved. Autograd agrees with fine-step finite differences
  to 1e-9.
- **The field at a point is defined for a frozen batch.** It is the drift a new sample would feel, joining the
  column normalization of the batch.

### The curl does not produce orbiting

The late trajectories of 20 fixed probe inputs were tested for circulation. *Coherence* is the net signed
area each probe sweeps around its mean, as a share of the total area: 1 for steady rotation. It is compared
with a null that keeps the probe's own steps in random order. On synthetic data this test gives 1.00 for a
noisy limit cycle and 0.28 (null 0.29) for a random walk.

| | coherence | shuffled-step null | probes with p < 0.05 |
|---|---|---|---|
| base, batch 256, iterations 1,000–2,000 (bimodal / ring / swiss) | 0.10 / 0.14 / 0.19 | 0.30–0.32 | 0 of 100 per dataset |
| base, batch 1,024, iterations 3,000–6,000 (ring / swiss) | 0.06 / 0.06 | 0.19 / 0.18 | 0 of 60 per dataset |

Late motion circulates *less* than a random walk with the same steps. It is confined back-and-forth jitter
around an equilibrium, not orbiting. Four times less minibatch noise and three times more training do not
change this, even though curl/div at the samples is still 0.32–0.53 in those runs. The long late path lengths
(4–10× the net displacement) are jitter, not limit cycles.

### Phase 2: damping (2D, 5 seeds, paired)

Paired differences against the base run of the same seed (* = 95% interval excludes 0). The late path is
smoothed over 50 iterations, for iterations 1,000–2,000, as % of base (base: 3.26 / 2.55 / 4.89).

| variant | Δ late path, % (bimodal / ring / swiss) | Δ W2 late | Δ MMD² late |
|---|---|---|---|
| Euler, η = 0.5 (control) | −9 / −8 / +5 | −0.010 / −0.011 / +0.008 | within noise |
| Heun, η = 0.5 | −13 / −12 / 0 | −0.097 / −0.022 / −0.001 | within noise |
| Heun, η = 1 | −9 / 0 / +10 | −0.052 / −0.015 / −0.015 | within noise |
| EMA-pull, matched, β = 0.1 | **−50* / −44* / −68*** | −0.090 / −0.012 / −0.026 | within noise |
| EMA-pull, raw scale, β = 0.1 | −56* / −43* / −65* | −0.066 / +0.011 / −0.037 | within noise |
| EMA-pull, matched, β = 0.3 | −69* / −65* / −84* | −0.057 / +0.053 / **+0.060*** | swiss **+3.1e-3*** |
| EMA-pull, raw β = 0.3 / 0.5, matched β = 0.5 | stall: training freezes | W2 +0.7 to +1.7* | |
| EMA-push, the proposal's sign (raw and matched, all β) | **diverges, in all 90 runs** | | |
| reference: train with the curl-free field | −29 / +64 / −2 | −0.139 / +0.089 / −0.008 | within noise |
| reference: train with row softmax | fails on bimodal (W2 2.2) and is unstable on the ring | | |
| **control: base, evaluate EMA weights** | (EMA weights, not comparable) | −0.015 / −0.003 / −0.019 | **−3.8e-3* / −5.1e-3* / −1.5e-3*** |

What Phase 2 shows:
- **Heun does nothing measurable.** Nor does rescaling the drift (Euler η = 0.5), as expected: Adam makes
  the step size largely irrelevant. Heun is no better than Euler here, likely because each step moves samples
  much less than the field's length scale.
- **The proposal's EMA term, taken literally, is anti-damping.** `V + β(f_θ − f_θ̄)` pushes the target
  away from the EMA, which works like momentum: every one of 90 runs diverged, raw or matched. With the sign
  flipped (pull toward the EMA) and a small β, late jitter falls by 45–70% with no measurable fit change.
  That meets the pre-registered "helps" rule. With a larger β, training freezes.
- **But the second half of the rule fails: there were no limit cycles to damp.** The circulation test finds
  none in any trained variant. A generator trained with the *curl-free* field moves through late training like
  the baseline (coherence 0.12–0.21, no significant probes). EMA-pull is a proximal damper on minibatch
  jitter, not a cure for curl.
- **For fit, plain EMA weights do better and cost nothing.** Evaluating EMA weights of the unmodified
  baseline improves MMD² on all three datasets. EMA-pull's fit changes are within noise.

The large-batch check and MNIST below say the same.

### The low-noise check (batch 1,024, 6,000 iterations; 3 seeds; ring and swiss roll)

| | Δ W2 late (ring / swiss) | Δ smoothed late path (ring / swiss) |
|---|---|---|
| Heun, η = 1 | +0.002 / −0.011 | −0.04 / −0.10 (of 4.7 / 7.4) |
| EMA-pull (matched, β = 0.3) | +0.06 / −0.035 | −2.9 / −5.8* |

Heun has no effect. EMA-pull shortens the late paths, as at batch 256.

### MNIST and Fashion-MNIST latents (3 seeds)

| | Δ FD, MNIST | Δ latent W2, MNIST | Δ FD, Fashion | Δ latent W2, Fashion |
|---|---|---|---|---|
| Heun, η = 1 | −5.9 | +0.044 | −2.2 | +0.011 |
| EMA-push, matched (proposal's sign), β = 0.1 / 0.3 / 0.5 | diverged | diverged | — | — |
| EMA-pull, matched, β = 0.1 | −5.9* | −0.095* | +2.0 | −0.099* |
| EMA-pull, matched, β = 0.3 / 0.5 | +27* / +1215* (collapse) | | — | — |
| **control: base, evaluate EMA weights (no damping term)** | −4.4 | −0.057* | +0.6 | −0.056* |

The late path in the first two latent coordinates also shrinks: −6.2* (EMA-pull) and −8.9* (EMA weights)
on MNIST, out of 13.9.

What MNIST adds:
- **The EMA-pull gain is mostly noise averaging.** Its small-β gain is matched by plain EMA weights. Head to
  head it is tied on FD (−1.5), with latent W2 −0.04* and MMD² +0.001*: noise averaging, which EMA weights
  already provide, not curl damping.
- **The proposal's literal sign diverges.** Rescaled to the drift's size or not, the `+β(f_θ − f_θ̄)` term
  extrapolates away from the EMA, which is momentum, and it blows up.

### What the late motion is (where A and B meet)

The transport penalty from Experiment A shortens the late probe paths more cleanly than any damper:
- λ = 0.01: −30 / −26 / −36%* (bimodal / ring / swiss roll), with no fit cost.
- λ = 0.1: −51* / −44* / −64*%.
- Net late displacement: 0.44 / 0.28 / 0.83 for the baseline, 0.20 / 0.19 / 0.26 at λ = 0.01.

Together with the switch-off result and the absence of circulation, this suggests what Experiment B was
looking at. Drift pins down the distribution but not which noise point goes where, so late in training the
map keeps wandering along those free directions, on top of minibatch jitter. It does not orbit. The cure is
to remove the freedom (the transport penalty), not to damp a rotation.

## Deviations from the proposal, and integrity notes

- **Deviations, each with its reason in PLAN.md:**
  - multi-temperature baseline;
  - fit averaged over the last 20% of training;
  - exact derivatives instead of finite differences for the curl;
  - the EMA term run raw and drift-matched, with the damping sign added;
  - controls and diagnostics beyond the proposal: Euler η = 0.5, EMA-weights evaluation, a curl-free
    generator, circulation coherence, cross-seed agreement;
  - extensions: Gaussians, MNIST, Fashion-MNIST, the low-noise check, and the λ remedies (scale-free form,
    switch-off schedule).
- **Pre-registered vs exploratory.** The decision rules in PLAN.md were fixed before the Experiment A and B
  runs. Everything listed under its amendments 5–8 was added after seeing results and is exploratory.
- **Bugs found and fixed during the work:**
  - A file-naming bug (`Path.with_suffix` on names with dots) let dotted Experiment B variants overwrite each
    other mid-sweep. It was caught at run 138; the 6 affected files were deleted and the variants rerun.
    Experiment A names have no dots and were unaffected; every cached run was then checked to load with a
    matching config.
  - Diverging runs crashed the evaluation. They now report NaN and were rerun.
  - The first extension sweep smoothed late paths over only the first 2 latent coordinates. Those numbers are
    labelled as such.
- **Machines.**
  - Run on a laptop (ARM CPU): most 2D runs, namely Experiment A, the base, Euler, Heun, EMA-pull and part of
    the normalization references.
  - Run on x86 cloud CPUs: the EMA-push, normalization-reference and EMA-weights-control runs, the κ runs and
    all extensions.
  - Run on a GPU: the large-batch check.
  - Pairing (same initial weights, same noise and data batches per seed) holds on every machine, but the
    numbers are not bit-identical across machines.
- **Statistics.** Many paired comparisons; single "*" marks are 95% intervals that don't correct for
  multiple comparisons. The conclusions above rest on effects with the same sign on every dataset, or large
  ones.

## Compute

- **Laptop CPU.** About 300 of the 2D runs (around 1 minute each on one core, 9 in parallel), plus all
  reports and figures.
- **Rented cloud machines.** Everything else: 13 jobs on CPU pods (16 vCPU) and a small GPU (RTX PRO 4000),
  112 machine-minutes in total, about $1. No single job took more than 15 minutes.

## Files

- `docs/PLAN.md`: the pre-registered plan and its amendments.
- `experiments/drifting_experiments.py`: baseline, Experiments A and B, the low-noise check, reports.
  - `sweep a|b|blong` runs the experiments; `report a|b` writes the tables and figures.
- `experiments/extensions.py`: Gaussian ground truth, MNIST and Fashion-MNIST (`mnist-prep`, `mnist`), and
  the cross-seed agreement analysis (`agreement`).
- `results/baseline_final/summary.md`: the 5-seed baseline.
- `results/exp_a_summary.md`, `results/exp_a_transport.png`: Experiment A.
- `results/exp_b_summary.md`, `results/exp_b_curl_and_damping.png`, `results/exp_b_effects.png`: Experiment B.
- `results/extensions/`: `gaussian_ot.md`, `mnist.md`, `fmnist.md`, `agreement.md`, `mnist_samples.png`,
  `fmnist_samples.png`.
- Not in the repository (about 500 MB): the per-run caches `results/runs/` and `results/extensions/runs/`
  (each run's config, metrics, history, trajectories and, for the extensions, weights), and the MNIST
  autoencoders and latents. `experiments/README.md` lists the commands that recreate them.
