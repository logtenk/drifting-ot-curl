# Drifting Models: a transport penalty and a curl check

[Drifting Models](https://arxiv.org/abs/2602.04770) are a new kind of one-step generator. During training,
each generated sample is nudged toward the real data (the "drift"), and the network learns to output the
nudged samples. We tested two proposed changes to it on problems small enough to measure everything exactly:
2D toy shapes, and 16-number codes of MNIST digits and Fashion-MNIST clothing images.

**Part 1** walks through the findings in plain words. **Part 2** has the definitions, numbers, caveats and
code. To run the demos, see [Quick start](#quick-start).

## Part 1: what we found

### 1. Left alone, the model picks an arbitrary noise-to-data mapping

The generator turns random noise into data, but nothing in training says which noise point should become
which data point, so every training run scrambles it differently. Below, each noise point keeps its color in
the output: the two runs without the penalty (columns 2 and 3) color the shapes differently.

![Each noise point keeps its color in the output. Without the penalty two runs scramble the colors differently; with it both match the cheapest assignment.](demos/figures/02_transport_penalty.png)

### 2. A small "don't move far" penalty makes every run learn the same, shortest mapping

A small cost on how far each noise point travels makes every run learn nearly the same mapping, close to the
cheapest one possible (columns 4 to 6 above), at little or no cost to sample quality. On MNIST, two runs with
the penalty mostly draw the same digit from the same noise (top row, right half); without it they agree only
by chance (left half).

![The same noise drawn by different runs: two runs without the penalty give unrelated digits, two runs with it give mostly the same digits](results/extensions/mnist_samples.png)

### 3. The drift has a swirl, but samples don't go in circles

The drift is not a pure downhill push: it also swirls around each cluster of data (red and blue on the
left), which raised the worry that samples would orbit forever. They don't. Late in training they jitter in
place (right), so the proposed anti-swirl fixes had nothing to fix.

![Left three panels: the swirl of the drift under three versions of the method. Right: late-training paths of 20 samples, which jitter instead of circling](demos/figures/03_curl_no_orbits.png)

### 4. The swirl does turn the mapping when the model can't fit lopsided data

With a model too simple to fit a pinwheel, a shape that is not its own mirror image, the swirl never dies out
and slowly rotates the whole mapping, forever. Each snapshot looks fine, but averaging the model's weights
over training (the common "EMA" trick) blends rotated copies and shrinks the output to 38% of its size (top
right). Without the swirl (bottom row), nothing turns.

![Top: with the method's drift the model's mapping keeps turning and its weight average shrinks. Bottom: with a swirl-free drift neither happens](demos/figures/04_curl_stirs.gif)

### 5. Keeping the penalty on stops the turning

The same small penalty from finding 2 locks the mapping in place, and the averaged model is fine again. It has
to stay on while the average is collected: switching it off early lets the turning come back.

### 6. On real image data the swirl mostly cancels, but the mapping still wanders

In 16 dimensions the swirls at different points pull in different directions and largely cancel. Even so,
the mapping keeps drifting, with or without the swirl, until each noise point ends up somewhere unrelated.
On Fashion-MNIST a faint steady rotation also survives.

### 7. Weight averaging usually survives that, unless the mapping moves too fast

Averaging a network's weights over the usual window still gives sharp images, even though the mapping has
moved (left: different digits from the model's, but crisp). When the mapping moves fast, as in our widest
network, the average breaks (middle), and keeping the penalty on prevents it (right).

![The same 8 noise inputs through the model, the average of its weights, and the average of its outputs: MNIST at width 512, Fashion-MNIST at width 2048, and the same with the penalty](results/motion/overview_samples.png)

### In short

- For a well-defined, reproducible noise-to-data mapping, add the small transport penalty.
- If you average weights over long stretches of training, check that the mapping isn't drifting, or keep the
  penalty on.

## Part 2: details

### Setup

Drifting Models ([Deng et al., 2026](https://arxiv.org/abs/2602.04770)) train a one-step generator
f: noise → data. At each step a *drift field* V pulls the generated samples toward the data and pushes
them apart from each other. The generator is then regressed onto `stopgrad(f(ε) + V)`.

This repository tests two proposed changes, on problems small enough to measure exactly: 2D toy
distributions, Gaussians with a known optimal-transport map, and the latent spaces of MNIST and
Fashion-MNIST autoencoders.

- **A. Transport-cost penalty.** Add `λ E‖f(ε) − ε‖²` to the loss. Many maps push the noise onto the data
  distribution; the penalty should single out the optimal-transport (OT) one.
- **B. Curl damping.** The method's double-softmax drift field is not a gradient field. Does its rotational
  part make samples orbit instead of settling? If so, do a Heun step or an EMA target damp it?
- **C. When does the curl circulate?** A follow-up to B. It builds toys where the curl does make samples go
  round, finds what that hurts, and tests what prevents it. Then it checks what survives on 16-d image
  latents.

### Findings

**A works. With λ = 0.01 the generator learns (nearly) the OT map, and different seeds learn the same map.**

| | 2D toys (bimodal / ring / swiss roll) | Gaussian, d = 2 / 8 / 32 | MNIST latents | Fashion-MNIST latents |
|---|---|---|---|---|
| distance from OT, λ = 0 → 0.01 | OT gap 0.52 / 0.78 / 0.87 → 0.02 / 0.07 / 0.17 | ‖f − T*‖² / ‖T* − id‖² 1.61 / 3.37 / 5.02 → 0.07 / 0.14 / 0.45 | OT gap 0.64 → 0.02 | OT gap 0.57 → 0.11 |
| do two seeds learn the same map? | disagreement 0.9–1.1 → 0.02–0.04 | disagreement 0.7–1.0 → 0.01–0.17 | same digit for the same noise: 10% (chance) → 56% | same class: 10% → 49% |
| fit, λ = 0 → 0.01 | W2 no worse | depends on the transport scale | FD 54.5 → 58.5 (within noise) | FD 49.1 → 51.5 (significant) |

- **OT gap.** The share of the map's transport that is unnecessary: 0 for an OT map. **Disagreement**: 0 for
  the same map, 1 for unrelated maps. T* is the closed-form OT map of the Gaussian targets.
- **The drift alone leaves the map arbitrary.** Without the penalty, 77–87% of the ring and swiss roll
  transport is wasted.
- **The penalty is cheap, but λ needs tuning per dataset.** Too much pulls the map toward the identity and
  hurts the fit. Annealing λ to 0 over the last 20% of training kept most of the OT gain at a smaller fit
  cost. Switching it off halfway, or scaling it to the drift's size, worked worse.
- **It does not improve sample quality.** What it buys is a well-defined map, for interpolation, editing and
  reproducibility across retrains.

**B: the curl is real, but it causes no orbiting, so the dampers have nothing to fix.**

- **The field rotates.** At the generated samples, RMS curl is 25–50% of RMS divergence under the double
  softmax, about half that under the row softmax alone, and exactly 0 for the unnormalized kernel.
- **Samples do not orbit.** Late in training they circulate *less* than a random walk with the same steps
  (coherence 0.10–0.19 against a null of 0.30–0.32; no probe significant). This holds with 4× larger
  batches too. A generator trained on an exactly curl-free field moves the same way.
- **Heun has no measurable effect.** The proposed EMA target `(1 − β)V + β(f_θ − f_θ̄)` pushes away from
  the EMA model's output, acting like momentum: it diverged in all 90 runs. With the sign flipped it damps late jitter,
  but plain EMA weights give the same or better fit.
- **The late motion is the map wandering among equally good maps.** The transport penalty from A removes
  that freedom and shortens late paths by 26–36% at λ = 0.01.

**C (follow-up): the curl can make the map circulate, but only in a model that can't fit chiral data. Then it
hurts weight averaging, not the fit.**

- **Why B saw nothing.** The non-gradient part of the drift can only move samples along directions that
  leave the generated density unchanged: it "stirs" the map. It vanishes with the drift once the generator
  fits. Without normalization, the drift is exactly a gradient flow, of MMD with a Matérn-3/2 kernel.
- **A toy where it circulates.**
  - The generator is affine (x = Aε + b), trained on a pinwheel, data that is not its own mirror image.
  - Its best fit is a round blob, so turning costs nothing. The fit is never exact, so the drift never
    vanishes.
  - The map turns at −0.25 rad per 1,000 steps, for as long as it trains. The mirrored pinwheel turns it the
    other way. A symmetric ring, or a curl-free field, doesn't turn it at all.
- **What it hurts.** The samples are fine at every moment. A long weight average (EMA, decay 0.9999) blends
  the turning map and keeps only 38% of the spread, exactly as predicted from the rate. Its MMD² is 8× worse.
- **The fit barely suffers.** A generator that can only rotate a fixed template turns forever too, but pays
  under 2% in MMD². The curl only wins where the fit barely depends on the angle.
- **Fixes (C5).** Anything that stops the turning saves the average, but it has to stay on while the average
  is collected:

  | fix | weight average keeps | verdict |
  |---|---|---|
  | none | 38% | |
  | λ = 0.01, kept on | 100% | fixes |
  | EMA-pull toward the model's short average (matched, β = 0.1) | 100% | fixes |
  | curl-free field | 100% | fixes |
  | λ = 0.01, annealed over the last 20% | 94% | leaks: the average's MMD² ends 19% above the model's |
  | Heun step | 58% | partly |
  | λ = 1e-3 | 43% | no |
  | λ = 0.01, first half only | 42% | no |

- **One prediction failed.** The swiss roll's leftover map asymmetry at λ = 0.01 is not caused by the curl: a
  curl-free field leaves the same asymmetry.
- **Demo 4** animates the toy (Part 1, finding 4).

![Experiment C: the affine toy's map turns, the transport penalty locks it, the weight average shrinks as predicted, a rigid template turns, and the MLP shows no handedness-set tilt](results/curl/curl_toys.png)

**C on image latents (C6, C7): the curl is diluted, but a long weight average can still break.** The same
questions on the 16-d MNIST and Fashion-MNIST autoencoder latents, with an affine generator and MLPs of
width 16 to 2048, trained for 100,000 steps (3 seeds).

![C7 overview. a, b: how far the width-512 map moves against lag, with the curl, without it, and with λ = 0.01. c: whether a plane spins, per generator, on MNIST and Fashion-MNIST. d-f: FD of long weight averages against the checkpoints they average.](results/motion/overview.png)

- **The curl's push is diluted.** At each point the curl turns one plane, and in 16-d those planes point in
  random directions, so their pushes largely cancel. The net push toward rotating the noise is about 0.1%
  (MNIST) and 0.5% (Fashion-MNIST), against 2.1% for the 2D pinwheel.
- **The map wanders anyway (a, b).** Rotating the noise leaves the generated distribution unchanged, so
  nothing fixes which noise point becomes which image. Minibatch noise moves the map along that freedom until
  a fixed noise input lands somewhere unrelated, within about 30,000 steps. The curl-free field wanders just
  as much. λ = 0.01 holds it at a low plateau.
- **A spin survives only on Fashion-MNIST (c).** There the curl turns one output plane steadily at every
  width, by 0.05–0.16 rad per 1,000 steps. On MNIST only the affine generator spins. Neither the curl-free
  field nor λ = 0.01 spins on either data set.
- **Why the usual EMA mostly survives.** For a network, averaging weights is not averaging outputs. The
  weight average of two checkpoints is a new, sharp map, not a blend of the two (Part 1, finding 7). That holds
  while the checkpoints stay close in weight space: 20,000–30,000 steps at width 512 (less where the map
  spins), under 10,000 at width 2048.
- **What breaks it: two sources, which add (d–f).**
  - *Wandering.* On MNIST (d) nothing spins, and removing the curl doesn't help. The decay-0.9999 EMA is
    even 22% better than the checkpoints it averages; only the 50,000-step average loses (+20%).
  - *Spin.* On Fashion-MNIST (e, f), removing the curl cuts the long averages' loss 4–8×.
  - At width 2048 (f) the map moves faster, and even the decay-0.9999 EMA loses 86%.
- **λ = 0.01, kept on, pins the map and suppresses both.** Up to width 512 even the 50,000-step average loses
  at most 2%. At width 2048 it cuts the EMA's loss from 86% to 6%.

| FD of the weight average vs what it averages | spin | EMA, decay 0.9999: with curl / curl-free / λ = 0.01 | 50,000-step average: with curl / curl-free / λ = 0.01 |
|---|---|---|---|
| MNIST, width 512 | no | −22% / −17% / −16% | +20% / +27% / −13% |
| Fashion-MNIST, width 512 | yes | +3% / +7% / −4% | +81% / +20% / +2% |
| Fashion-MNIST, width 2048 | yes, 2× faster | +86% / +18% / +6% | +465% / +59% / +21% |

The sample strip in Part 1 (finding 7) shows the same 8 noise vectors at the end of training (seed 0):
the model, the EMA of its weights (decay 0.9999), and the EMA of its outputs.
- **MNIST, width 512.** The weight EMA draws different digits from the model's, since the map has moved within
  the EMA's window, but they are sharp. Averaging the outputs instead blurs them.
- **Fashion-MNIST, width 2048.** The map moved too far within the window. Some of the weight EMA's items are
  smeared, and the output EMA is a gray blur.
- **With λ = 0.01** the map moves little within the window, so averaging the outputs no longer blurs: the
  weight and output EMAs are sharp and show nearly the same items.

**What to check in a real model.** Three cheap checks, from saved checkpoints and the outputs of fixed noise:
how far the map decorrelates over the averaging window; whether the antisymmetric part of the outputs' lag
covariance is consistent across the two halves of the window (a spin); and the FD of the weight midpoint of
two checkpoints one window apart. If any fires, keep a small transport penalty on through the averaging window.

**Caveats.** 16-d latents and 3 seeds. The learning rate was the same at every width, so "wider" here also
means "bigger steps". The curl-free field doesn't train at widths 16 and 64, so the curl comparison rests on
the affine generator and widths 512 and 2048. The split into wandering and spin was read off the results, not
predicted.

All comparisons are paired over 5 seeds (3 for the extensions and C6–C7), with 95% intervals. Metrics and decision
rules were fixed before the intervention runs. [`docs/RESULTS.md`](docs/RESULTS.md) has every table and caveat.

### Quick start

```bash
pip install -r requirements.txt            # torch, numpy, scipy, matplotlib; CPU is enough

python demos/01_drifting_basics.py         # 1-3 min
python demos/02_transport_penalty.py       # 2 min
python demos/03_curl_no_orbits.py          # 1 min
python demos/04_curl_stirs.py              # 6 min
```

Times are for an 8-vCPU cloud machine. Each demo prints its numbers and writes a figure to `demos/figures/`. The
demos use [`drifting.py`](drifting.py): the datasets, the drift field, a trainer and the metrics, in about
300 lines. For the same settings and seed it trains bit-for-bit the same model as the full experiment code.

### Demos

#### 1. A drifting model fits each toy set

[`demos/01_drifting_basics.py`](demos/01_drifting_basics.py) trains the baseline on the three toy sets.
The baseline is a 4-layer MLP trained for 2,000 iterations at batch 256, with the double-softmax drift
summed over τ ∈ {0.05, 0.1, 0.2}. The drift's size E‖V‖² falls as the samples approach the data.

![Demo 1](demos/figures/01_drifting_basics.png)

#### 2. The transport penalty selects the OT map

[`demos/02_transport_penalty.py`](demos/02_transport_penalty.py) trains λ = 0 and λ = 0.01, two seeds
each. Every noise point is colored by its angle, and each output gets the color of the noise point it came
from (figure: Part 1, findings 1 and 2).
- **λ = 0.** Each seed scrambles the colors differently.
- **λ = 0.01.** Both seeds reproduce the coloring of the exact OT assignment, computed by solving the
  assignment problem between 2,000 noise points and 2,000 data points.

What it printed (one run per cell, so W2 readings vary by about ±0.1; the 5-seed study found no fit cost):

| | ring, λ = 0 | ring, λ = 0.01 | swiss roll, λ = 0 | swiss roll, λ = 0.01 |
|---|---|---|---|---|
| OT gap (seed 0, seed 1) | 0.85, 0.83 | 0.05, 0.11 | 0.84, 0.88 | 0.18, 0.18 |
| transport / OT cost (1 = optimal) | 6.55, 5.45 | 0.98, 1.05 | 6.93, 9.16 | 1.06, 1.16 |
| W2 to the data (floor: 0.18 ring, 0.15 swiss roll) | 0.30, 0.39 | 0.19, 0.26 | 0.29, 0.18 | 0.19, 0.20 |
| disagreement between the two seeds | 0.97 | 0.05 | 0.60 | 0.02 |

#### 3. The drift field has curl, but samples do not orbit

[`demos/03_curl_no_orbits.py`](demos/03_curl_no_orbits.py) freezes the batch at iteration 1,500 on the
ring. It maps the curl of the field one more sample would feel, under three normalizations of the same
state; derivatives are exact (autograd). It then tests the late paths of 20 fixed noise inputs for
circulation, against a null that replays each probe's own steps in random order.

The figure is in Part 1, finding 3.

What it printed:
- **Curl.** RMS curl / RMS divergence at the generated samples is 0.50 under the double softmax, 0.15 under
  the row softmax alone, and 0.00 for the unnormalized kernel. The double softmax's curl sits in lobes
  around each mode, right where the samples are.
- **Late paths.** Circulation is 0.16, against 0.32 when each probe's steps are shuffled, and no probe is
  significant at p < 0.05. The probes jitter in place, sometimes hopping to a neighboring mode, but they do
  not loop.

#### 4. In a model that can't fit, the curl stirs the map and shrinks a weight average

[`demos/04_curl_stirs.py`](demos/04_curl_stirs.py) trains Experiment C's toy.
- **The toy.** An affine generator, x = Aε + b, learns a pinwheel of five curved arms. The best it can do is a
  round blob. A round blob looks the same at any angle, so nothing resists the drift's small spin.
- **The animation.** Each frame shows the model's outputs for 600 fixed noise points, with one slice of the
  noise highlighted, beside its weight average (EMA, decay 0.9999). The top row uses the method's field, the
  bottom row the curl-free one.

The animation is in Part 1, finding 4.

What it printed:
- **The method's field.** The map turns at −0.242 rad per 1,000 steps (835° over 60,000 steps), while the blob
  itself holds still. The weight average keeps 38% of the spread, as predicted from the turning rate alone.
- **The curl-free field.** The map holds still (+0.004 rad per 1,000 steps), and the weight average keeps 100%.

For why this needs a model that can't fit, and the fixes that work, see Experiment C in
[`docs/RESULTS.md`](docs/RESULTS.md) and the interactive explainer in
[`results/curl/explainer/`](results/curl/explainer/).

### The method, and the two changes

For a generated batch x (which also serves as the negatives) and a data batch y⁺,

```
logits  = −‖x_i − y_j‖ / τ                     over the columns [y⁺, x], self pairs masked
A       = sqrt(softmax_rows(logits) ⊙ softmax_cols(logits))
W⁺, W⁻  = A⁺ · ΣA⁻,  A⁻ · ΣA⁺                   (cross-sum weights)
V(x_i)  = Σ_j W⁺_ij (y⁺_j − x_i) − Σ_j W⁻_ij (x_j − x_i),   summed over τ ∈ {0.05, 0.1, 0.2}
loss    = E‖f(ε) − stopgrad(f(ε) + V)‖²  [+ λ E‖f(ε) − ε‖²]          (A)
```

These are `compute_V` and `train` in [`drifting.py`](drifting.py). `train` also has the Heun target from
B. The other B variants (the EMA terms, the normalization references and the EMA-weights control) are in
the experiment code.

### The full study

[`experiments/`](experiments/) holds the code that produced every number in
[`docs/RESULTS.md`](docs/RESULTS.md), about 980 training runs in all.
[`experiments/README.md`](experiments/README.md) lists the commands.

- [`docs/proposal.md`](docs/proposal.md): the original experiment proposal.
- [`docs/PLAN.md`](docs/PLAN.md): the plan fixed before the runs, with every later amendment and its reason.
- [`docs/RESULTS.md`](docs/RESULTS.md): the full report, with the verdict, all tables and the deviations
  from the proposal.
- [`results/`](results/): summary tables and figures.
  - [`exp_a_transport.png`](results/exp_a_transport.png): arrows ε → f(ε) across λ, metrics against λ,
    and paired effects.
  - [`exp_b_curl_and_damping.png`](results/exp_b_curl_and_damping.png): curl maps, probe trajectories and
    convergence curves.
  - [`exp_b_effects.png`](results/exp_b_effects.png): paired effects of the dampers.
  - [`extensions/mnist_samples.png`](results/extensions/mnist_samples.png) and
    [`extensions/fmnist_samples.png`](results/extensions/fmnist_samples.png): the same noise decoded by
    different seeds and variants.
  - [`curl/curl_toys.png`](results/curl/curl_toys.png) and [`curl/ema_mitigation.png`](results/curl/ema_mitigation.png):
    Experiment C and its fixes. Their tables are [`curl/summary.md`](results/curl/summary.md) and
    [`curl/ema_mitigation.md`](results/curl/ema_mitigation.md).
  - [`curl/latent.png`](results/curl/latent.png): C6. [`motion/overview.png`](results/motion/overview.png) and
    [`motion/overview_samples.png`](results/motion/overview_samples.png): C7 at a glance.
    [`motion/motion.png`](results/motion/motion.png) and [`motion/motion_samples.png`](results/motion/motion_samples.png)
    have every generator; the tables are in [`motion/summary.md`](results/motion/summary.md).
  - [`curl/explainer/`](results/curl/explainer/): an interactive page. It shows the drift field with its curl, a
    loop you can resize to read the net push, the toy training (the model beside its weight average), and the
    fixes. Serve it with `python -m http.server -d results/curl/explainer`, then open http://localhost:8000.

### Layout

```
drifting.py              core: data, drift field, curl, trainer, metrics
demos/                   four runnable demos and their figures
experiments/             full study: drifting_experiments.py (2D, A and B), extensions.py (Gaussian, MNIST),
                         curl_toys.py (C1-C6), map_motion.py (C7)
docs/                    proposal, pre-registered plan, full results
results/                 summary tables and figures from the full study
```

## Reference

```bibtex
@article{deng2026drifting,
  title   = {Generative Modeling via Drifting},
  author  = {Deng, Mingyang and Li, He and Li, Tianhong and Du, Yilun and He, Kaiming},
  journal = {arXiv preprint arXiv:2602.04770},
  year    = {2026}
}
```

This repository is an independent study and is not affiliated with the paper's authors.
