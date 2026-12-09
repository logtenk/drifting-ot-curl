# Experiment Proposal: Regularizing & Stabilizing Drifting Models

**Objective:** Implement a fast 2D toy benchmark of **Drifting Models** (Deng et al., *Generative Modeling via Drifting*) and evaluate two extensions:

1. **Transport-Cost Penalty** to "rectify" the 1-step pushforward map toward an Optimal Transport (OT) mapping.
2. **Helmholtz-Hodge Damping** to diagnose and suppress rotational/oscillatory dynamics caused by non-conservative drifting fields.

---

## 0. Baseline Setup (2D Toy Benchmark)

Implement a self-contained PyTorch script on 2D synthetic datasets where input noise $\epsilon \sim \mathcal{N}(0, I_2)$ and output $x = f_\theta(\epsilon) \in \mathbb{R}^2$ share the same dimensionality:

* **Datasets:** (a) Bimodal Gaussian (like Fig. 3), (b) 8-Gaussians ring, (c) Swiss Roll.
* **Generator $f_\theta$:** 4-layer MLP (hidden dim 256, SiLU/GELU), trained with AdamW (`lr=1e-3`, `N=256`, `N_pos=256`, `N_neg=256`, 2,000 iterations).
* **Baseline Drifting Field (`compute_V`):**
* Pairwise $L_2$ distances with Laplacian kernel $k(x, y) = \exp(-\Vert{}x - y\Vert{} / \tau)$, $\tau = 0.1$ (or multi-temp $\{0.05, 0.1, 0.2\}$).
* Mask self-distances on `dist_neg` (`+ 1e6 * eye(N)`).
* Double-softmax normalization across both rows (`dim=-1`) and columns (`dim=-2`) of the concatenated logit matrix: $A = \sqrt{A_{\text{row}} \odot A_{\text{col}}}$.
* Split into $A_{\text{pos}}, A_{\text{neg}}$, weight by cross-sums ($W_{\text{pos}} = A_{\text{pos}} \cdot \sum A_{\text{neg}}$, $W_{\text{neg}} = A_{\text{neg}} \cdot \sum A_{\text{pos}}$), and compute $V = W_{\text{pos}} y^+ - W_{\text{neg}} y^-$.


* **Baseline Loss:**

$$\mathcal{L}_{\text{drift}} = \mathbb{E}_\epsilon \left[ \Vert{} f_\theta(\epsilon) - \text{stopgrad}(f_\theta(\epsilon) + V) \Vert{}^2 \right]$$



---

## 1. Experiment A: Transport-Cost Penalty (OT Rectification)

### Hypothesis

Because $f_\# p_\epsilon = p_{\text{data}}$ has infinitely many solutions, $\mathcal{L}_{\text{drift}}$ does not constrain *how* $f_\theta$ warps the noise space. Adding a quadratic transport cost should break this degeneracy, encouraging a smoother, lower-energy (approximate Optimal Transport) pushforward map with straighter noise-to-data displacements and better latent interpolations.

### Implementation

Modify the training loss to:


$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{drift}} + \lambda \, \mathbb{E}_\epsilon \left[ \Vert{} f_\theta(\epsilon) - \epsilon \Vert{}^2 \right]$$

* **Sweep:** $\lambda \in \{0.0, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$.
* **Optional Variant (Annealed $\lambda$):** Decay $\lambda \to 0$ over the last 20% of training to see if the OT bias is preserved without sacrificing final distribution fit.

### Metrics & Visualizations to Log

1. **Distribution Fit:** 2-Wasserstein distance ($W_2$) or RBF-MMD between 2,000 generated samples and 2,000 real samples.
2. **Transport Energy:** $\mathbb{E}_\epsilon [\Vert{} f_\theta(\epsilon) - \epsilon \Vert{}^2]$.
3. **Map Smoothness:** Average Frobenius norm of the Jacobian $\mathbb{E}_\epsilon [\Vert{} \nabla_\epsilon f_\theta(\epsilon) \Vert{}_F^2]$ (estimated via Hutchinson's trace estimator or exact `torch.func.jacrev` since $d=2$).
4. **Plot:** Side-by-side quiver/displacement plots connecting $\epsilon \to f_\theta(\epsilon)$ for 100 fixed noise points across $\lambda$ values (check for reduced path crossings).

---

## 2. Experiment B: Helmholtz-Hodge Damping (Suppressing Curl & Limit Cycles)

### Hypothesis

In `compute_V`, applying double-softmax normalization makes $V(x)$ **non-conservative** ($\nabla \times V \neq 0$). By the Helmholtz-Hodge decomposition ($V = -\nabla \Phi + \nabla \times A$), the rotational component $\nabla \times A$ can induce limit cycles or late-stage oscillations where particles orbit the target modes instead of settling to $V = 0$.

### Phase 1: Diagnostic (Does Curl Actually Exist?)

Before damping, measure the rotational component directly on the 2D plane:

1. Evaluate $V(x)$ on a dense $40 \times 40$ 2D grid around the data support at iterations $\{100, 500, 1500\}$.
2. Compute the 2D scalar curl $\omega(x) = \frac{\partial V_y}{\partial x} - \frac{\partial V_x}{\partial y}$ via finite differences, and the divergence $\nabla \cdot V$.
3. Compare the curl-to-divergence ratio $\frac{\Vert{}\nabla \times V\Vert{}}{\Vert{}\nabla \cdot V\Vert{}}$ across three kernel normalizations:
* Double-softmax (default)
* Single-softmax over $y$ only
* Unnormalized kernel (conservative baseline)


4. Track 20 fixed probe inputs $\{\epsilon_k\}$ across training iterations and plot their trajectories $x_k(t) = f_{\theta_t}(\epsilon_k)$ to visually check for orbiting/oscillation.

### Phase 2: Damping Interventions

Test two damping mechanisms against the baseline:

1. **Heun / Midpoint Damping (2nd-Order Correction):**
Rotational fields cause 1st-order Euler steps ($x + V(x)$) to spiral outward. Compute a predictor-corrector target:

$$\tilde{x} = x + \eta V(x), \quad x_{\text{target}} = \text{stopgrad}\!\left(x + \frac{\eta}{2}\big(V(x) + V(\tilde{x})\big)\right)$$



*(Note: $V(\tilde{x})$ is evaluated against the same batch $y^+, y^-$.)*
2. **Temporal Velocity Damping (EMA Drift Target):**
Maintain a fixed probe buffer (or use an EMA generator $f_{\bar{\theta}}$) to damp high-frequency rotational updates:

$$V_{\text{damped}}(x) = (1 - \beta) V(x) + \beta \big(f_\theta(\epsilon) - f_{\bar{\theta}}(\epsilon)\big)$$



Test $\beta \in \{0.0, 0.1, 0.3, 0.5\}$ and step-size damping $\eta \in \{0.5, 1.0\}$.

### Metrics & Visualizations to Log

1. **Convergence Speed:** Log-scale plot of $\mathbb{E}[\Vert{}V\Vert{}^2]$ and $W_2$ distance vs. training iteration.
2. **Trajectory Oscillation:** Total path length $\sum_t \Vert{}x_k(t+1) - x_k(t)\Vert{}$ of fixed probe points during the second half of training (iterations 1,000–2,000). Lower path length at equal/better $W_2$ indicates suppressed limit cycles.
3. **Plot:** 2D curl heatmaps overlaid with the $V(x)$ vector field, plus probe trajectory plots.

---

## 3. Deliverables Requested from Claude

1. A clean, runnable PyTorch script (`drifting_experiments.py`) implementing the baseline, Experiment A, and Experiment B.
2. Summary tables comparing all variants on $W_2$ / MMD, Transport Energy, Jacobian norm, and late-stage probe path length.
3. Saved matplotlib figures:
* `exp_a_transport.png` (displacement arrows + metrics vs. $\lambda$)
* `exp_b_curl_and_damping.png` (curl heatmaps + probe trajectories + $\Vert{}V\Vert{}^2$ convergence curves)


4. A brief verdict on whether either intervention improves upon the baseline and whether it is worth scaling to image latents.
