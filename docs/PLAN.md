# Analysis plan (fixed 9 Dec 2026, before any Experiment A or B run)

This plan fixes the metrics, controls and decision rules for `proposal.md` before the
results are seen. Changes after that point are listed under "Amendments" with a reason.

## Common setup

- **Baseline field.** Multi-temperature double-softmax drift, τ ∈ {0.05, 0.1, 0.2}, fields summed,
  if the 3-seed check confirms it beats τ = 0.1 on all three datasets. Otherwise τ = 0.1.
- **Training.** 4-layer SiLU MLP (hidden 256), AdamW (lr 1e-3, wd 0.01), N = N_pos = 256,
  generated batch reused as negatives (N_neg = N, self pairs masked), 2,000 iterations.
- **Seeds.** 5 per variant (0-4). Variants are **paired**: in a given seed every variant has the
  same initial weights and the same noise and data batches. Effects are reported as paired
  differences against the baseline of the same seed: mean, and a 95% t interval over 5 seeds.
- **Evaluation sets.** Fixed per dataset and shared by every run: 2,000 noise points, 2,000 real
  points, and a second 2,000 real points for the sampling floor.
- **Fit.** W2 (exact optimal assignment, 2,000 vs 2,000) and unbiased RBF MMD²
  (bandwidths 0.1, 0.3, 1). The baseline showed that bimodal W2 mainly tracks the 1-2% mode-mass
  split, so a fit change counts only if W2 and MMD² agree or the change exceeds the seed spread.
- **Multiple comparisons.** About 20 variant-dataset pairs per metric. Single intervals that
  exclude 0 are treated as suggestive. A claim needs the same sign on all three datasets, or a
  large effect.

## Experiment A: transport-cost penalty

Variants: λ ∈ {0, 1e-4, 1e-3, 1e-2, 1e-1} constant, plus λ ∈ {1e-3, 1e-2, 1e-1} annealed
(linear decay to 0 over the last 20% of iterations).

- **Primary: OT suboptimality of the learned map**, `gap = E‖f(ε) − ε‖² − W2²(ε, f(ε))` on the
  2,000 evaluation points. The second term is the cheapest way to move the same noise points onto
  the generator's own output set. `gap = 0` means the map is (empirically) the OT map onto what it
  generates. This separates "more OT-like" from "fits worse", which raw transport energy mixes.
  It is reported relative to transport energy.
- **Secondary:** transport energy E‖f(ε) − ε‖² (also as a ratio to the noise→data OT cost
  W2²(ε, data)), Jacobian E‖∂f/∂ε‖²_F, map asymmetry E‖J − Jᵀ‖²_F / E‖J‖²_F (a Brenier map
  is a gradient, so J is symmetric), and crossings among the 100 displacement segments ε → f(ε).
  The crossing count of the exact discrete OT plan on the same 100 noise points is the reference.
- **Decision rule.** λ "rectifies" the map if the OT gap falls on all three datasets while W2 and
  MMD² do not get worse beyond the seed spread. The best λ is the largest one that meets that
  rule. A drop in OT gap that comes with a clearly worse fit is reported as a trade-off.

## Experiment B: curl diagnostics and damping

**Phase 1 (diagnostic).** At iterations 100, 500 and 1,500 of the baseline runs, the field the
batch state induces at new query points is evaluated for three normalizations of the same state:
double softmax, row softmax only, and the unnormalized kernel. The unnormalized field is written
as a sum of radial fields, Σ k(x, y)(y − x), so it is exactly curl-free and checks the code.
Derivatives are exact (autograd), not finite differences: a 40×40 grid over the data has spacing
≈ 0.15, coarser than τ = 0.05. The ratio RMS(curl)/RMS(div) is reported on the 40×40 grid and at
1,000 fresh generated samples. The fresh samples matter more, because that is where the field acts.

**Phase 2 (damping).**
- Heun with η ∈ {0.5, 1}.
- Euler with η = 0.5 as a control: under Adam, rescaling the drift alone barely matters, so this
  separates the Heun correction from the step size.
- EMA target, β ∈ {0.1, 0.3, 0.5}, EMA decay 0.99, in both signs:
  - `ema-push`: the proposal's literal `V + β(f_θ − f_θ̄)`, which extrapolates away from the EMA,
    so it acts like momentum;
  - `ema-pull`: `β(f_θ̄ − f_θ)`, which pulls the target toward the EMA output, so it acts as damping.
- Reference generators trained with the row-softmax and unnormalized fields.

- **Primary:** late-stage probe path length (iterations 1,000-2,000, 20 fixed probes), both raw
  and smoothed with a 50-iteration moving average. The raw length is dominated by minibatch
  jitter, so the smoothed length is the one that can show systematic orbiting.
- **Secondary:** E‖V‖² and W2 against iteration (evaluated every 100 iterations), final W2 and
  MMD², and net late displacement.
- **Decision rule.** Damping "helps" if the smoothed late path length falls at equal or better fit
  (as in A). It only shows that limit cycles existed if (i) Phase 1 finds clearly non-zero curl
  where the samples are, and (ii) the baseline's smoothed probe paths show circulation rather than
  steady drift.

## Amendments

All four were made before any Experiment A or B run had finished. They are based only on the
baseline runs and on 200-iteration smoke tests.

1. **Fit is averaged late in training.** W2 and MMD² are averaged over the evaluations in the last
   20% of training (iterations 1,600-2,000, every 100), not read at iteration 2,000 alone. In the
   baseline runs, single-evaluation W2 swings by ±0.1 between neighbouring evaluations, as much as
   the effects being measured.
2. **Multi-temperature baseline adopted under a looser rule.** On late-averaged fit
   (3 seeds), multi-temperature is clearly better on the ring (W2 0.336 vs 0.435, MMD² 1.2e-2 vs
   2.8e-2) and tied on bimodal (0.374 vs 0.350, MMD² 6.2e-3 vs 7.5e-3) and swiss roll (0.224 vs
   0.218). The rule above ("beats on all three") was stricter than needed for choosing a baseline,
   and the user asked for multi-temperature once checked. It is not worse anywhere beyond seed noise.
3. **The EMA term is run raw and scale-matched.** Taken literally, `(1 − β)V + β(f_θ − f_θ̄)`
   stalls training: at β = 0.3 the 200-iteration W2 stays at 1.99, because ‖V‖ is about 1e-3 early
   on while f_θ − f_θ̄ is in raw position units. Both versions are run:
   - `raw` (literal);
   - `m`, with the EMA term rescaled in each batch to the drift's RMS, so β is the share of the
     target it gets.
4. **Crossings need a reference.** The exact discrete OT plan between the 100 arrow noise points
   and 100 data points also crosses (54 pairs on the ring). With quadratic cost, segments of an
   optimal plan can cross; only positions at the same interpolation time cannot coincide. Crossings
   are therefore compared with that reference, and the OT gap stays primary.

Added after the base and Experiment A runs had finished (exploratory, not a pre-registered test):

5. **Circulation coherence.** The baseline's smoothed late paths turned out 4-10× longer than the
   net displacement. That could be orbiting, but also slow random wandering that a 50-iteration
   average does not remove, so path length alone cannot separate the two. Coherence is
   |Σ signed area swept around the mean| / Σ |signed area|, on the smoothed trajectory. It is 1 for
   steady rotation and about 0.3 for a random walk at this length. It is compared with a null that
   keeps each probe's raw steps in random order, smoothed the same way. Checked on synthetic data:
   a noisy limit cycle gives 1.00 (null 0.29, every probe significant), and a random walk gives 0.28
   (null 0.29, none significant).
6. **Follow-ups chosen after seeing results** (exploratory, reported as such):
   - **Low-noise check for B.** Batch 1,024, 6,000 iterations, ring and swiss roll, 3 seeds: base, Heun η = 1
     and EMA-pull (matched, β = 0.3). Late window: iterations 3,000-6,000. It tests whether limit cycles were
     only hidden by minibatch noise at batch 256.
   - **EMA-weights control** (`base-emaeval`). Train exactly like the base, then evaluate EMA weights
     (decay 0.99) with no damping term. It tests whether any EMA-pull gain is just noise averaging.
   - **Cross-seed map agreement.** Disagreement between seeds' maps on the same noise. The OT map is unique,
     so OT-like maps should agree across seeds.
   - **Extensions:** Gaussian targets with a closed-form OT map (d = 2, 8, 32), annealing on those after
     λ = 0.01 hurt the d = 2 fit, and MNIST in a 16-d autoencoder latent.
7. **Scale-free transport penalty** (remedy, added after the Gaussian, MNIST and Fashion-MNIST results).
   The fit cost of a fixed λ depends on the scale of the transport, so the penalty is also run in a matched
   form: the drift target is shifted by −κ·(RMS(D)/RMS(x − ε))·(x − ε). That is the direction of the λ
   penalty's gradient, rescaled in each batch to κ times the drift's RMS. κ ∈ {0.1, 0.3, 1}, run on the 2D
   sets (5 seeds), the Gaussians, MNIST and Fashion-MNIST (3 seeds).
8. **Train with λ, then without** (remedy, added after the κ form failed). λ ∈ {0.01, 0.1} for the first
   half of training, then λ = 0 for the second half (`lam_stop = 0.5`). Drift alone does not prefer any
   particular map, so the second half should repair the fit while moving the map only as far as that needs.
   Same datasets and seeds as amendment 7.
9. **Experiment C: when does the curl make samples circulate?** (exploratory; added on 10 Dec 2026, after
   Experiment B and after a 2-seed scratch check of C2 and C3, whose results I had seen: the map rotated in
   C2, and the template kept turning in C3 for k = 6 and 7.) Script: `curl_toys.py`; outputs in `results/curl/`.
   - **Reasoning.** The part of V that is not a gradient moves samples only along directions that keep the
     generated density fixed. It changes which noise point goes where (it "stirs" the map), not the fit, and
     it vanishes with V when the generator fits. Circulation therefore needs three things:
     - a residual V that never vanishes (a generator that cannot fit exactly);
     - a direction to push along;
     - chiral data. Curl changes sign under a mirror image, so mirror-symmetric data cancels the push.

     The pinwheel (5 curved arms, radius about 1.6) and the mirror images of it and of the swiss roll are
     added as data.
   - **C1: field level.** For an isotropic Gaussian q matched to the data's mean and second moment, the push
     along q's rotation is E[V·u] / (RMS|V| · RMS|u|), with u = R90 (x − mean). It is measured over 400
     batches, for every dataset and the double, row and unnormalized fields. A gradient field gives exactly 0.
   - **C2: affine generator.**
     - Setup: x = Aε + b, AdamW (lr 1e-3, weight decay 0.01), batch 256, multi-temperature field.
       Rotating ε leaves q unchanged, so the angle φ of the rotation factor of A is a free direction.
     - Runs (5 seeds, 6,000 iterations): pinwheel, mirrored pinwheel, ring and swiss roll, with the double and
       the unnormalized field; the pinwheel with λ ∈ {1e-3, 1e-2}.
     - Long runs (5 seeds, 60,000 iterations): pinwheel and ring with the double field, for the EMA.
     - Metrics: the late rotation rate, the slope of φ over the second half; the spread of the EMA generator
       relative to the live one (mean singular value of A, averaged over the last 20%), for decays 0.99,
       0.999 and 0.9999; and MMD² and W2 of the live and EMA generators at the end.
     - Rules:
       - "Rotates" if the rate's 95% interval excludes 0 with |rate| ≥ 0.05 rad per 1,000 iterations, and the
         mirrored pinwheel has the opposite sign.
       - "Does not rotate" if |rate| < 0.02, or the interval includes 0. This is expected for the ring and for
         the unnormalized field.
       - For a steady rate ω per iteration, an EMA with decay d has spread (1 − d) / |1 − d e^{iω}|. The
         prediction "holds" if, for d = 0.9999 in the long pinwheel runs, the measured ratio is within 0.1 of
         this value computed from the same run's ω.
       - λ "locks" the rotation if |rate| < 0.02.
   - **C3: rigid template.**
     - Setup: x = R_φ T, where only φ is learned and T is sampled fresh from a fixed template. Templates: k
       straight arms with the pinwheel's radial profile (k = 5, 6, 7), and the pinwheel itself (well
       specified). Data: the pinwheel; for k = 7 also its mirror image. Double and unnormalized fields,
       5 seeds, 8,000 iterations. The configuration repeats every 2π / lcm(5, k).
     - Metrics:
       - travel over iterations 4,000-8,000, in periods;
       - the force on φ over one period (48 angles, 100 batches each);
       - MMD² against fixed evaluation sets, over the late half and at the best angle of that scan.
     - Rules: it "runs" if |travel| ≥ 2 periods in every seed, and "locks" if |travel| < 1 period in every
       seed. Running hurts the fit by the late mean MMD² minus the best-angle MMD², reported relative to
       the best.
   - **C4: the 2D MLP (the one new prediction).**
     - Hypothesis: at λ = 0.01 the swiss roll kept the most map asymmetry (0.30, against 0.01 and 0.05 on the
       achiral sets). If the curl causes it, the map is tilted in a direction set by the data's handedness.
     - Metric: a signed tilt, jac_skew = E[J21 − J12] / √(2 E‖J‖²_F). It equals sin φ for a scaled rotation
       by φ.
     - Variants (the setup of Experiment A, 5 seeds, 2,000 iterations, no Phase-1 snapshots):
       - `skew-base`, λ = 0;
       - `skew-lam1e-02`, λ = 0.01;
       - `skew-nonem-lam1e-02`, λ = 0.01 with the unnormalized (curl-free) field rescaled in each batch to the
         double field's RMS.
     - Datasets: swiss roll, pinwheel and their mirror images; the ring as an achiral control for
       `skew-lam1e-02`.
     - Rule: the tilt is "chiral" if, at λ = 0.01 with the double field, its 95% interval excludes 0 on a set
       and on its mirror image with opposite signs. It is "curl-driven" if, in addition, the curl-free field's
       |mean| is below half the double field's. A chiral tilt that the curl-free field keeps is chiral but not
       curl-driven.
10. **C5: does a curl mitigation save the long weight average?** (exploratory; added on 11 Dec 2026, after
    C2 showed that a decay-0.9999 EMA keeps only 38% of the toy's spread.) Script: `curl_toys.py mitigate`.
    - **Setup.** The C2 affine generator on the pinwheel, double-softmax field, 60,000 iterations, 5 seeds,
      compared with the cached C2 long runs (no mitigation).
    - **Variants and predictions** (predictions written before the runs):
      - `lam1e-02`: λ = 0.01 throughout. Predicted to fix it: the rotation locks (C2), so the EMA has nothing
        to blur.
      - `lam1e-03`: λ = 1e-3. Predicted not to help: it only slowed the rotation (−0.20 against −0.25 rad
        per 1,000 iterations).
      - `lam1e-02-anneal`: λ = 0.01, decayed linearly to 0 over the last 20% (Experiment A's schedule).
        Predicted to help only partly: the rotation should restart once λ falls below the locking point,
        inside the window the EMA averages.
      - `lam1e-02-stop50`: λ = 0.01 for the first half, then 0 (amendment 8's schedule). Predicted not to
        help: the second half turns freely.
      - `heun-eta1`: the Heun target from Experiment B. Predicted not to help: the push is a real part of the
        field, not a step-size error.
      - `pull-m-b0.1`: Experiment B's EMA-pull: matched, β = 0.1, pulling toward a decay-0.99 EMA. Predicted
        to slow or stop the rotation. Matched scaling makes the pull as large as the drift, far above the
        roughly 2% push along the free direction.
      - `curl-free`: the unnormalized field. Predicted to fix it, since C2 found no rotation.
    - **Metrics:**
      - the rotation rate over the second half, and the rotation over the last 10,000 iterations;
      - the spread of the decay-0.9999 EMA relative to the live model at the final iteration;
      - MMD² and W2 of the live and EMA generators at the end.
    - **Rule** (on the mean final EMA spread over seeds; the unmitigated runs give 0.38):
      - "fixes" if ≥ 0.9;
      - "partly" if 0.5-0.9;
      - "does not help" if < 0.5.

      A fix that makes the live model's MMD² clearly worse (by more than its seed spread) is reported as a
      trade-off.
11. **C6: does the stirring happen in 16 dimensions?** (exploratory; added on 11 Dec 2026, after C2-C5.)
    Script: `curl_toys.py latent`.
    - **Setup.**
      - Data: the 16-d MNIST autoencoder latents from the extensions, with their temperatures (0.02, 0.04 and
        0.08 × the median distance) and FD scoring.
      - Generators:
        - affine, x = Aε + b. It cannot fit the latents. Rotating ε leaves its output unchanged, which gives
          16·15/2 = 120 free rotation planes.
        - the extensions' MLP (hidden 512).
      - Fields:
        - the double softmax;
        - a curl-free control, `none-m`. In 16-d the raw unnormalized field is too small (about 1e-10) for
          Adam, so it is rescaled in each batch to the double field's RMS. One scalar per batch keeps it
          curl-free.
      - Training: AdamW (lr 1e-3, weight decay 0.01), batch 256, 60,000 iterations, 3 seeds.
    - **Metrics** (late window: iterations 30,000-60,000):
      - **Map motion.** 1,000 fixed probe noise vectors are tracked every 500 iterations. D(Δ) is their mean
        displacement over a lag Δ, relative to the outputs' RMS spread.
        - α is the slope of log D against log Δ for Δ from 500 to 4,000.
        - About 1 is a steady drift, about 0.5 a random walk, and about 0 jitter around a fixed map.
      - **Affine rotation.** R is the rotation factor of A. Steps log(R_{t+1}R_tᵀ) are summed over the late
        window.
        - Net rotation rate: the summed step's norm / √2, in rad per 1,000 iterations.
        - Coherence: the summed step's norm over the summed step norms. 1 means a steady turn in fixed planes.
      - **The long average.** EMA spread (√tr Cov of outputs, EMA over live) for decays 0.99, 0.999 and 0.9999,
        and FD and latent W2 of the live and EMA generators at the end.
      - **Field level.** The share of the drift field's Jacobian that is rotation, ‖J − Jᵀ‖_F / ‖J + Jᵀ‖_F, at
        100 generated samples with the batch frozen at the end. It is exactly 0 for a gradient field.
    - **Rules:**
      - "steady stirring" if α ≥ 0.8 (and, for the affine generator, coherence ≥ 0.8);
      - "wandering" if α is 0.3-0.8;
      - "settled" if α < 0.3.
      - "Long-EMA harm" if the decay-0.9999 spread is < 0.9 and its FD is worse than the live model's by more
        than the seed spread, while the curl-free control shows neither.
    - **Predictions** (written before the runs):
      - affine generator, double field: steady stirring with some long-EMA harm, size unknown;
      - MLP, double field: no steady stirring, since in 2D the MLP's residual push was too small;
      - curl-free controls: no stirring.
12. **C7: is the late map motion on image latents bounded, diffusive or a hidden spin, and does it hurt a
    long weight average beyond lag?** (exploratory; added on 11 Dec 2026, after an outside review of C6.)
    Script: `map_motion.py`. Written after a 1,200-iteration smoke test (a code check whose numbers mean
    nothing) and before any full-length run.
    - **Why.** The review argued three things.
      - The MLP's late back-and-forth in C6 could be diffusion along the free directions. That would keep
        decorrelating checkpoints over the 10⁴-step horizon of a decay-0.9999 EMA.
      - A few planes could spin coherently under the noise. C6 had no rotation measure for the MLP.
      - A capacity-limited generator, whose V never vanishes, is the regime where this would hurt.

      C6 also left a confound. Its MLP's FD was still falling in the late window, so a long EMA lags a
      model that is still improving. That cost is not averaging harm.
    - **Setup.**
      - Data: MNIST 16-d latents (as in C6), with Fashion-MNIST as a replication.
      - Generators: affine (positive control), and MLPs of width 16, 64 and 512 (C6's).
      - Fields:
        - the double softmax;
        - the size-matched curl-free field `none-m`;
        - the double softmax with λ = 0.01 throughout.
      - Training: AdamW (lr 1e-3, weight decay 0.01), batch 256, 100,000 iterations, 3 seeds, paired.
        Late window: the second half.
    - **Metrics.**
      - **Motion.** MSD(Δ) of 256 fixed probe outputs, snapshotted every 10 iterations, for Δ from 10 to
        30,000.
        - Decorrelation r(Δ) = MSD / (2 × output variance): 0 means the same map, 1 means as unrelated as two
          independent maps.
        - Slopes of log MSD against log Δ over 10–100, 100–1,000 and 1,000–10,000 iterations.
      - **Spin.** S(Δ) is the antisymmetric part of the probes' lag covariance, after centring each probe's
        trajectory.
        - Consistency: the cosine between S of the two halves of the window.
        - Cross-validated rate: the top rotation plane of one half's S, its rotation over Δ measured on the
          other half, in that plane's orientation, averaged both ways.
        - For the affine generator, C6's direct rotation measure as a cross-check.
      - **The long average.** At the end, the decay-0.9999 weight EMA against two references:
        - lag-matched: the EMA-weighted mean of the live checkpoints' metrics, evaluated every 2,500
          iterations, i.e. the mean quality of what the average is made of;
        - the output EMA: the same decay applied to the outputs of fixed noise, which is what a weight
          average does to a linear generator.

        FD is primary; spread, latent MMD², latent W2 and class KL are secondary.
      - **Residual.** The late E‖V‖² over the output variance.
      - **Weight vs output midpoints** (`connect`). Checkpoints are saved every 10,000 iterations of the
        late window. For each pair:
        - the decorrelation of their maps;
        - the fit of the weight midpoint and of the output midpoint, against the endpoints' mean.

        This tests the review's claim that averaging the weights of maps that have drifted apart breaks
        linear mode connectivity. For the affine generator the two midpoints are the same.
      - **Feature space** (`pullback`). A field computed on features y = φ(x) reaches x as
        G = J_φᵀ V(φ(x)). The Hessian terms of dG are symmetric, so skew(dG) = J_φᵀ skew(J_V) J_φ: an
        encoder can reshape the curl but cannot create it. This is checked numerically on a random smooth
        encoder.
    - **Rules.**
      - **Motion**, per run, from the MSD slope over Δ = 1,000–10,000; a condition takes its seeds'
        majority:
        - "bounded" if < 0.4;
        - "diffusive" if 0.4–1.4;
        - "ballistic" if ≥ 1.4.
      - **Spin**: consistency at Δ = 1,000 ≥ 0.5 in every seed, and the cross-validated rate > 0 in every
        seed. It is "harmful spin" if the rate is also above 0.048 rad per 1,000 iterations, where a
        decay-0.9999 EMA keeps less than 90% of that plane.
      - **Averaging**, at decay 0.9999 on FD:
        - "harm" if the weight EMA is worse than lag-matched in every seed and by more than 5% on average;
        - "helps" if it is better in every seed;
        - else "neutral".
      - **Attribution.** An effect is attributed to the curl only if the double field shows it and the
        curl-free field does not. λ "suppresses" it if the λ = 0.01 field does not show it.
    - **Predictions** (written before the runs):
      1. Affine, double field: spin (it is the positive control; C6 measured 0.088 rad per 1,000
         iterations). Affine, curl-free: no spin.
      2. MLP-512, double field: diffusive by slope, but strongly decorrelated (r(10⁴) ≥ 0.3); no spin. The
         average helps or is neutral, and the output EMA shrinks the spread far more than the weight EMA.
      3. MLP-16 and MLP-64: a larger residual and diffusive motion. Spin is possible but not harmful;
         averaging neutral.
      4. Curl-free fields: the same motion class as the double field; no spin.
      5. λ = 0.01: r(10⁴) at most half that at λ = 0, and no spin. The average helps or is neutral.
      6. Midpoints, MLP-512: no barrier (the weight midpoint's FD at most the endpoints' mean, even at a
         lag of 50,000), while the output midpoint is clearly worse and shrinks the spread.
      7. Pullback: the identity holds to rounding, and a curl-free feature field stays curl-free in x.
      8. Fashion-MNIST gives the same classes as MNIST.
    - **Follow-up: width 2048** (added on 11 Dec 2026, before its runs, after seeing the Fashion-MNIST table
      above).
      - **What prompted it.** On Fashion-MNIST, the MLPs' maps spin (consistency 0.67–0.89 at a lag of 1,000)
        and decorrelate strongly, but their weight average does not blur, unlike their output average. That
        immunity rests on the generator being nonlinear in its weights. Wide networks become more linear in
        their weights over short spans, so the blur could return at scale.
      - **Setup.** An MLP of width 2048 on Fashion-MNIST, with the same three fields and seeds as above, run on
        a GPU. The evaluations still run on the CPU.
      - **Prediction.** The midpoint nonlinearity κ (see `weight_table`) falls with width. The weight average
        stays clearly better than the output average at width 2048. It stays neutral or better against the
        lag-matched mean (the averaging rule above).
      - **What happened.** The nine runs took 94 minutes, not the estimated 50: they were limited by Python
        overhead, with nine processes sharing one GPU. Their run and `connect` stages finished 1 minute before
        the machine's time limit.
        - Expecting a timeout, I had started a reduced rerun (double softmax only, 3 seeds) on a second
          machine.
        - I stopped it after 10 minutes, once the originals were done. It wrote nothing.
