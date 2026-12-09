"""Demo 3: the drift field has curl, but the trained samples do not orbit.

The method's double-softmax normalization makes the drift field non-conservative. This demo
measures how much, and whether that rotation makes samples circle late in training.

1. It trains the baseline on the 8-Gaussian ring and freezes the batch at iteration 1,500.
2. For that frozen state it measures the field one more sample would feel, under three
   normalizations of the same state:
   - the double softmax (the method's);
   - the row softmax only;
   - the unnormalized kernel, a sum of radial fields and so curl-free.
   Curl and divergence use exact autograd derivatives.
3. It follows 20 fixed noise inputs through the second half of training, and tests their paths
   for circulation against a null that replays each probe's own steps in random order.

    python demos/03_curl_no_orbits.py              # about 1 minute
"""
import argparse

import numpy as np
import torch
from style import DIVERGING, GRAY, INK, INK2, plane, plt, save

from drifting import (TrainConfig, circulation_test, field_derivs, moving_average, sample_data,
                      train)

NORMS = {"double": "double softmax (the method)", "row": "row softmax only", "none": "unnormalized kernel"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="ring")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=2000)
    a = ap.parse_args()
    snap = int(0.75 * a.iters)

    gp = torch.Generator().manual_seed(20_000)  # the study's probe noise (then 100 arrow and 1,000 support points)
    probes = torch.randn(20, 2, generator=gp)
    torch.randn(100, 2, generator=gp)
    support_eps = torch.randn(1000, 2, generator=gp)
    res = train(TrainConfig(dataset=a.dataset, seed=a.seed, iters=a.iters), probes=probes, snapshot_at=(snap,))
    s = res["snapshots"][snap]
    xb, yb = s["batch"], s["data"]
    with torch.no_grad():                       # fresh samples from the same generator: where the curl matters
        support = s["model"](support_eps)

    lim = 3.0
    n = 120
    gx, gy = np.meshgrid(np.linspace(-lim, lim, n), np.linspace(-lim, lim, n))
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1))
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    curls = {}
    for norm in NORMS:
        _, curl, _ = field_derivs(grid, xb, yb, norm=norm)
        _, cs, ds = field_derivs(support, xb, yb, norm=norm)
        ratio = float(cs.pow(2).mean().sqrt() / ds.pow(2).mean().sqrt())
        curls[norm] = (curl.numpy().reshape(n, n), ratio)
        print(f"{NORMS[norm]:28s} RMS curl / RMS div at generated samples: {ratio:.3f}")
    vmax = np.quantile(np.abs(curls["double"][0]), 0.99)
    for ax, norm in zip(axes, NORMS):
        curl, ratio = curls[norm]
        im = ax.imshow(curl, origin="lower", extent=(-lim, lim, -lim, lim), cmap=DIVERGING,
                       vmin=-vmax, vmax=vmax, interpolation="bilinear")
        q = torch.tensor(np.stack(np.meshgrid(np.linspace(-lim, lim, 17), np.linspace(-lim, lim, 17)), -1).reshape(-1, 2))
        V, _, _ = field_derivs(q, xb, yb, norm=norm)
        V = V / (V.norm(dim=1, keepdim=True) + 1e-12)     # direction only
        ax.quiver(q[:, 0], q[:, 1], V[:, 0], V[:, 1], color=INK2, alpha=0.55, width=0.004, scale=28)
        ax.scatter(*xb.T, s=2, c=INK, lw=0)
        plane(ax, lim)
        ax.set_title(f"curl of the drift, {NORMS[norm]}\nRMS curl / RMS div at samples: {ratio:.2f}")
    cb = fig.colorbar(im, ax=axes[:3], fraction=0.015, pad=0.01)
    cb.set_label("curl  ∂V_y/∂x − ∂V_x/∂y", color=INK2)
    cb.outline.set_visible(False)

    start = a.iters // 2
    stats = circulation_test(res["traj"], start)
    late = moving_average(res["traj"][start:], 50)
    ax = axes[3]
    data = sample_data(a.dataset, 2000, torch.Generator().manual_seed(0))
    ax.scatter(*data.T, s=2, c=GRAY, lw=0)
    for k in range(late.shape[1]):
        ax.plot(late[:, k, 0], late[:, k, 1], color="#257de0", lw=0.8)
        ax.plot(*late[-1, k], "o", ms=2.5, color=INK)
    plane(ax, lim)
    ax.set_title(f"20 probes, iterations {start:,}–{a.iters:,} (smoothed)\n"
                 f"circulation {stats['coherence']:.2f} vs {stats['null']:.2f} if steps were shuffled")
    print(f"late probe circulation {stats['coherence']:.3f}, shuffled-step null {stats['null']:.3f}, "
          f"significant probes {stats['frac_significant']:.0%}")
    fig.suptitle(f"The drift field is rotational (curl ≠ 0, batch frozen at iteration {snap:,}), "
                 "yet late in training the samples jitter rather than orbit", y=1.02, fontsize=10.5)
    save(fig, "03_curl_no_orbits.png")


if __name__ == "__main__":
    main()
