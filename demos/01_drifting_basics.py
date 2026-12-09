"""Demo 1: a drifting model learns each toy distribution in a single step.

Trains the baseline generator on the three toy sets. The baseline uses the double-softmax drift
summed over the temperatures 0.05, 0.1 and 0.2, for 2,000 iterations with batch 256. The figure
shows real against generated samples, and the size of the drift E||V||^2 during training. The field
shrinks as the generated distribution approaches the data.

    python demos/01_drifting_basics.py              # 1-3 minutes on a CPU
"""
import argparse
import time

import numpy as np
import torch
from style import DATASET_COLOR, DATASET_NAME, GRAY, GRID, INK2, plane, plt, save

from drifting import DATASETS, TrainConfig, eval_set, moving_average, train, w2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    for ax, ds in zip(axes, DATASETS):
        t0 = time.time()
        res = train(TrainConfig(dataset=ds, seed=a.seed, iters=a.iters))
        ev = eval_set(ds)
        with torch.no_grad():
            x = res["model"](ev["eps"])
        fit, floor = w2(x, ev["real"]), w2(ev["real2"], ev["real"])
        print(f"{ds:10s} W2 {fit:.3f} (two real samples: {floor:.3f})  {time.time() - t0:.0f}s")

        ax.scatter(*ev["real"].T, s=2, c=GRAY, lw=0, label="data")
        ax.scatter(*x.T, s=2, c=DATASET_COLOR[ds], lw=0, label="generated")
        plane(ax, lim=3.2)
        ax.set_title(f"{DATASET_NAME[ds]}\nW2 {fit:.2f}   (two real samples: {floor:.2f})")
        v2 = moving_average(np.asarray(res["v2"]), 25)
        axes[3].plot(np.arange(len(v2)) + 25, v2, color=DATASET_COLOR[ds], lw=1.5, label=DATASET_NAME[ds])

    axes[0].legend(loc="lower left", markerscale=4, handletextpad=0.2, fontsize=8)
    ax = axes[3]
    ax.set_yscale("log")
    ax.set_xlabel("training iteration")
    ax.set_title("drift size E‖V‖² (moving average of 25)")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, labelcolor=INK2)
    fig.suptitle("A drifting model fits each toy set with one network evaluation per sample "
                 "(gray: data, color: generated)", y=1.04, fontsize=10.5)
    save(fig, "01_drifting_basics.png")


if __name__ == "__main__":
    main()
