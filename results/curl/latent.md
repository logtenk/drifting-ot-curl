# C6: does the stirring happen in 16 dimensions? (MNIST autoencoder latents)

Exploratory (PLAN.md amendment 11). 60,000 iterations, 3 seeds; ± is a 95% t interval. Late window: the second half.

- α: slope of log D(Δ) against log Δ for Δ = 500-4,000 iterations, where D is the mean displacement of 1,000 fixed probe outputs over a lag Δ, relative to the outputs' RMS spread. About 1 is a steady drift, 0.5 a random walk, 0 jitter around a fixed map.
- Net rotation (affine only): the summed late rotation steps of A's rotation factor, in rad per 1,000 iterations; coherence 1 is a steady turn in fixed planes.
- Field rotation share: ‖J − Jᵀ‖_F / ‖J + Jᵀ‖_F of the drift field at 100 generated samples (0 for a gradient field).
- EMA spread: √tr Cov of the EMA generator's outputs over the live one's.

| generator | field | α | D(4,000) / spread | net rotation (rad / 1k it.); coherence | field rotation share | EMA spread 0.999 / 0.9999 | FD live → EMA 0.9999 | latent W2 live → EMA 0.9999 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| affine | double softmax | +0.56 ± 0.01 | 0.184 | +0.088 ± 0.005; 0.28 | 0.372 | 0.997 / 0.943 | 215.3 → 228.2 | 2.951 → 2.873 | wandering |
| affine | curl-free | +0.40 ± 0.04 | 0.122 | +0.039 ± 0.003; 0.14 | 0.000 | 0.998 / 0.988 | 314.6 → 320.2 | 3.272 → 3.257 | wandering |
| mlp | double softmax | +0.28 ± 0.01 | 0.880 | — | 0.365 | 0.999 / 0.975 | 41.7 → 39.2 | 2.230 → 2.115 | settled |
| mlp | curl-free | +0.26 ± 0.01 | 0.681 | — | 0.000 | 0.870 / 0.640 | 64.6 → 58.8 | 6.093 → 2.129 | settled |

Affine net-rotation plane angles (rad over the late window, largest first, seed 0): double softmax: [1.8635, 1.4763, 0.798, 0.7227]; curl-free: [0.777, 0.6041, 0.5027, 0.3479]
