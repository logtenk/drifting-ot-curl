"""Demo 2: a transport penalty turns an arbitrary map into (nearly) the optimal-transport map.

The drifting loss asks only that f(eps) be distributed like the data. Which noise point lands where
is left free, so two seeds of the baseline learn unrelated maps. Adding lam * E||f(eps) - eps||^2
with lam = 0.01 makes both seeds learn the same map, close to the exact optimal-transport (OT)
assignment of the noise to the data, at no measurable cost in fit.

Each noise point is colored by its angle. A map is drawn by coloring each output with the color of
the noise point it came from.

    python demos/02_transport_penalty.py                        # ring and swiss roll, about 2 minutes
    python demos/02_transport_penalty.py --datasets ring        # half that
"""
import argparse
import time

import numpy as np
import torch
from style import CYCLIC, DATASET_NAME, INK2, plane, plt, save

from drifting import (TrainConfig, eval_set, map_disagreement, ot_gap, train, transport, w2,
                      w2sq_assign)

LAMS = (0.0, 0.01)
SEEDS = (0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=["ring", "swissroll"])
    ap.add_argument("--iters", type=int, default=2000)
    a = ap.parse_args()

    rows = len(a.datasets)
    fig, axes = plt.subplots(rows, 6, figsize=(16, 2.9 * rows + 0.4), squeeze=False)
    for row, ds in zip(axes, a.datasets):
        ev = eval_set(ds)
        eps, real = ev["eps"], ev["real"]
        e = eps.numpy()
        color = CYCLIC((np.arctan2(e[:, 1], e[:, 0]) + np.pi) / (2 * np.pi))
        ot_cost, perm = w2sq_assign(eps, real)          # exact OT: eps[i] -> real[perm[i]]

        row[0].scatter(*eps.T, s=2, c=color, lw=0)
        row[0].set_title("noise ε, colored by angle")
        row[0].text(-0.08, 0.5, DATASET_NAME[ds], transform=row[0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=10.5)
        outs = {}
        for k, (lam, seed) in enumerate([(lam, s) for lam in LAMS for s in SEEDS], start=1):
            t0 = time.time()
            res = train(TrainConfig(dataset=ds, seed=seed, iters=a.iters, lam=lam))
            with torch.no_grad():
                x = res["model"](eps)
            outs[lam, seed] = x
            gap, ratio, fit = ot_gap(eps, x), transport(eps, x) / ot_cost, w2(x, real)
            print(f"{ds:10s} lam {lam:<5g} seed {seed}: OT gap {gap:.2f}, transport / OT cost {ratio:.2f}, "
                  f"W2 {fit:.3f}  {time.time() - t0:.0f}s")
            row[k].scatter(*x.T, s=2, c=color, lw=0)
            row[k].set_title(f"λ = {lam:g}, seed {seed}\nOT gap {gap:.2f} · W2 {fit:.2f}")
        row[5].scatter(*real[perm].T, s=2, c=color, lw=0)
        row[5].set_title("exact OT assignment\nnoise → data (OT gap 0)")
        lim = 1.1 * float(torch.cat([eps, real]).abs().max())
        for ax in row:
            plane(ax, lim)
        dis = {lam: map_disagreement(outs[lam, 0], outs[lam, 1]) for lam in LAMS}
        print(f"{ds:10s} cross-seed disagreement: " + ", ".join(f"lam {k:g}: {v:.2f}" for k, v in dis.items()))
        for k, lam in ((1, 0.0), (3, 0.01)):            # centered under each pair of seeds
            row[k].text(1.0, -0.1, f"seeds disagree: {dis[lam]:.2f}", transform=row[k].transAxes,
                        ha="center", va="top", fontsize=8.5, color=INK2)
    fig.suptitle("Drift alone leaves the noise-to-data map arbitrary; λ = 0.01 selects the OT map.   "
                 "OT gap: share of the map's transport that is unnecessary.   "
                 "Seed disagreement: 0 = same map, 1 = unrelated.", y=1.0, fontsize=10)
    fig.tight_layout()
    save(fig, "02_transport_penalty.png")


if __name__ == "__main__":
    main()
