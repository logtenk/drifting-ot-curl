"""Demo 4: in a model that can't fit, the curl stirs the map forever and shrinks a weight average.

This is Experiment C's toy (docs/RESULTS.md, "Experiment C").
- The generator is affine, x = A eps + b. Its best fit to a pinwheel, five curved arms that are not their own
  mirror image, is a round blob.
- Turning a round blob changes nothing, so nothing resists the small rotational push that the method's
  double-softmax drift has on this data. The fit is never exact, so that push never fades.
- The demo trains the toy with the method's field and with the curl-free (unnormalized) field. It keeps an
  EMA of the weights with decay 0.9999, an average over about the last 10,000 steps, and animates both runs.

    python demos/04_curl_stirs.py              # about 7 minutes; the two runs train in parallel

With the default settings it trains bit for bit the same model as seed 0 of the study's 60,000-iteration
runs (experiments/curl_toys.py).
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from style import FIGURES, INK, INK2, ORANGE, ROOT, plane, plt, save

from drifting import compute_V

FIELDS = {"double": "the method's field (double softmax)", "none": "curl-free field (unnormalized)"}


def pinwheel(n: int, g: torch.Generator) -> torch.Tensor:
    """5 curved arms, radius about 1.6: the study's pinwheel."""
    r = 1.0 + 0.3 * torch.randn(n, generator=g)
    t = 0.05 * torch.randn(n, generator=g)
    ang = 2 * math.pi * torch.randint(0, 5, (n,), generator=g) / 5 + 0.25 * torch.exp(r)
    return 1.6 * torch.stack([r * ang.cos() - t * ang.sin(), r * ang.sin() + t * ang.cos()], 1)


def gauge_angle(A: torch.Tensor) -> float:
    """Angle of the rotation factor R in A = P R: x = A eps has the same distribution for every R."""
    U, _, Vh = torch.linalg.svd(A)
    R = U @ Vh
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def spread(A) -> float:
    return float(torch.linalg.svdvals(A).mean())


def run(norm: str, iters: int, decay: float, seed: int, every: int):
    """Train x = A eps + b with the drift loss (AdamW, lr 1e-3, batch 256); keep an EMA of (A, b)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    A = torch.nn.Parameter(torch.eye(2) + 0.1 * torch.randn(2, 2))
    b = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([A, b], lr=1e-3, weight_decay=0.01)
    A_ema, b_ema = A.detach().clone(), b.detach().clone()
    phi, prev, snaps = 0.0, gauge_angle(A.detach()), []
    for it in range(1, iters + 1):
        eps = torch.randn(256, 2, generator=g)
        y = pinwheel(256, g)
        x = eps @ A.T + b
        with torch.no_grad():
            V = compute_V(x.detach(), y, x.detach(), norm=norm)
        loss = (x - (x.detach() + V)).pow(2).sum(1).mean()          # E||f(eps) - stopgrad(f(eps) + V)||^2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            A_ema.lerp_(A, 1 - decay)
            b_ema.lerp_(b, 1 - decay)
            a = gauge_angle(A)
        phi += (a - prev + math.pi) % (2 * math.pi) - math.pi        # unwrapped
        prev = a
        if it % every == 0 or it == 1:
            snaps.append({"it": it, "phi": phi, "A": A.detach().clone(), "b": b.detach().clone(),
                          "A_ema": A_ema.clone(), "b_ema": b_ema.clone()})
    return norm, snaps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--decay", type=float, default=0.9999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=1000, help="iterations between animation frames")
    a = ap.parse_args()

    with ProcessPoolExecutor(2) as pool:
        runs = dict(pool.map(run, list(FIELDS), [a.iters] * 2, [a.decay] * 2, [a.seed] * 2, [a.every] * 2))

    for norm, snaps in runs.items():
        its = np.array([s["it"] for s in snaps])
        phis = np.array([s["phi"] for s in snaps])
        half = its >= a.iters // 2
        rate = np.polyfit(its[half], phis[half], 1)[0]
        last = snaps[-1]
        ratio = spread(last["A_ema"]) / spread(last["A"])
        predicted = (1 - a.decay) / abs(1 - a.decay * complex(math.cos(rate), math.sin(rate)))
        print(f"{FIELDS[norm]:36s} turning {1000 * rate:+.3f} rad per 1,000 steps (2nd half); weight average "
              f"keeps {ratio:.0%} of the spread (predicted from the rate: {predicted:.0%})")

    g = torch.Generator().manual_seed(3)
    eps = torch.randn(600, 2, generator=g)
    wedge = (torch.atan2(eps[:, 1], eps[:, 0]) >= 0) & (torch.atan2(eps[:, 1], eps[:, 0]) < math.pi / 3)
    data = pinwheel(1500, torch.Generator().manual_seed(5))
    lim = 3.6
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.9))
    arts = {}
    for r, norm in enumerate(FIELDS):
        for c, which in enumerate(("model", "average")):
            ax = axes[r, c]
            ax.scatter(*data.T, s=2, c="#e3e3e3", lw=0)
            pts = ax.scatter([], [], s=5, c="#9e9e9e", lw=0)
            hot = ax.scatter([], [], s=9, c=ORANGE if norm == "double" else INK, lw=0)
            hand, = ax.plot([], [], color=ORANGE if norm == "double" else INK, lw=2)
            ttl = ax.set_title("", fontsize=9)
            plane(ax, lim)
            arts[norm, which] = (pts, hot, hand, ttl)
    for r, norm in enumerate(FIELDS):
        axes[r, 0].set_ylabel(FIELDS[norm], color=INK, fontsize=9.5, labelpad=8)

    def frame(k):
        out = []
        for norm, snaps in runs.items():
            s = snaps[k]
            for which, (A, b) in (("model", (s["A"], s["b"])), ("average", (s["A_ema"], s["b_ema"]))):
                pts, hot, hand, ttl = arts[norm, which]
                x = eps @ A.T + b
                pts.set_offsets(x.numpy())
                hot.set_offsets(x[wedge].numpy())
                m = x[wedge].mean(0)
                hand.set_data([float(b[0]), float(m[0])], [float(b[1]), float(m[1])])
                if which == "model":
                    ttl.set_text(f"the model: turned {round(math.degrees(s['phi'])):+d}°")
                else:
                    ttl.set_text(f"its weight average: {spread(A) / spread(s['A']):.0%} of the spread")
                out += [pts, hot, hand, ttl]
        sup.set_text(f"step {snaps[k]['it']:,} of {a.iters:,}.  Grey star: the data.  Dots: the model's outputs "
                     f"for 600 fixed noise points;\nthe orange or black wedge is one 60° slice of the noise, "
                     f"followed through training. EMA decay {a.decay}.")
        return out

    sup = fig.suptitle("", fontsize=9, color=INK2, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    n = len(next(iter(runs.values())))
    anim = FuncAnimation(fig, frame, frames=n, blit=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "04_curl_stirs.gif"
    anim.save(path, writer=PillowWriter(fps=8), dpi=72)
    print(f"wrote {path.relative_to(ROOT)}")
    frame(n - 1)
    save(fig, "04_curl_stirs.png")


if __name__ == "__main__":
    main()
