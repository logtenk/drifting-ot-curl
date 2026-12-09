"""Drifting Models on 2D toy data, in one file.

Drifting Models (Deng et al., "Generative Modeling via Drifting", arXiv:2602.04770) train a one-step
generator f: noise -> data. Each step computes a drift field V at the generated batch (attraction to
data samples minus repulsion from the other generated samples) and regresses f(eps) onto
stopgrad(f(eps) + V).

This module has what the demos need:
- the toy datasets and the generator;
- the drift field, with the method's double-softmax normalization and two alternatives;
- its curl and divergence at any point, with exact derivatives;
- a trainer with the transport-cost penalty (Experiment A) and a Heun target (Experiment B);
- the metrics.

It is a compact copy of experiments/drifting_experiments.py. For the same settings and seed it trains
the identical model. The experiment script adds run caching, every variant and the reports.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

DATASETS = ("bimodal", "ring", "swissroll")
TAUS = (0.05, 0.1, 0.2)        # kernel temperatures; their fields are summed
EVAL_SEED = 10_000             # the fixed evaluation set used throughout the study


# ----------------------------------------------------------------- data and generator
def sample_data(name: str, n: int, g: torch.Generator) -> torch.Tensor:
    """The three toy sets, scaled to radius ~2-3 so they are comparable to N(0, I) noise."""
    if name == "bimodal":       # two equal Gaussians at (+-2, 0), std 0.3
        centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
        return centers[torch.randint(0, 2, (n,), generator=g)] + 0.3 * torch.randn(n, 2, generator=g)
    if name == "ring":          # 8 Gaussians on a circle of radius 2, std 0.1
        ang = torch.randint(0, 8, (n,), generator=g) * (2 * math.pi / 8)
        return 2.0 * torch.stack([ang.cos(), ang.sin()], 1) + 0.1 * torch.randn(n, 2, generator=g)
    if name == "swissroll":     # t in [1.5pi, 4.5pi], (t cos t, t sin t) / 5, noise std 0.1
        t = 1.5 * math.pi * (1 + 2 * torch.rand(n, generator=g))
        return torch.stack([t * t.cos(), t * t.sin()], 1) / 5 + 0.1 * torch.randn(n, 2, generator=g)
    raise ValueError(f"unknown dataset {name!r}")


def eval_set(dataset: str, n: int = 2000) -> dict:
    """Fixed evaluation noise and two independent real samples (the second gives the W2 floor)."""
    g = torch.Generator().manual_seed(EVAL_SEED)
    return {"eps": torch.randn(n, 2, generator=g), "real": sample_data(dataset, n, g),
            "real2": sample_data(dataset, n, g)}


def make_generator(hidden: int = 256) -> nn.Module:
    """4-layer SiLU MLP, 2 -> hidden -> hidden -> hidden -> 2."""
    return nn.Sequential(nn.Linear(2, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, 2))


# ----------------------------------------------------------------- drift field
def _cross(A: torch.Tensor, n_pos: int):
    """Cross-sum weights: W_pos = A_pos * sum(A_neg), W_neg = A_neg * sum(A_pos), per row."""
    A_pos, A_neg = A[:, :n_pos], A[:, n_pos:]
    return A_pos * A_neg.sum(1, keepdim=True), A_neg * A_pos.sum(1, keepdim=True)


def _drift(W_pos, W_neg, q, y_pos, y_neg):
    """sum_j W_pos (y_pos_j - q) - sum_j W_neg (y_neg_j - q). The cross-sum weights have equal row
    sums, so this equals W_pos y_pos - W_neg y_neg."""
    return (W_pos @ y_pos - W_pos.sum(1, keepdim=True) * q) - (W_neg @ y_neg - W_neg.sum(1, keepdim=True) * q)


def compute_V(x, y_pos, y_neg, taus=TAUS, norm: str = "double", mask_self: bool = True):
    """Drift field at the generated batch x, attracted to data y_pos and repelled by y_neg.

    Laplacian-kernel logits -||x - y|| / tau over the concatenated [y_pos, y_neg] columns.
      norm = "double": A = sqrt(softmax over rows * softmax over columns), the method's choice;
             "row":    A = softmax over rows only;
             "none":   the raw kernel / N, a sum of radial fields and therefore curl-free.
    In training y_neg is x itself; mask_self removes each sample's pull on itself.
    """
    n, n_pos = x.shape[0], y_pos.shape[0]
    d_neg = torch.cdist(x, y_neg)
    if mask_self:
        assert y_neg.shape[0] == n, "mask_self needs y_neg to be x itself"
        d_neg = d_neg + 1e6 * torch.eye(n, device=x.device, dtype=x.dtype)
    dist = torch.cat([torch.cdist(x, y_pos), d_neg], 1)
    V = torch.zeros_like(x)
    for tau in taus:
        logit = -dist / tau
        if norm == "double":
            W_pos, W_neg = _cross(torch.sqrt(logit.softmax(-1) * logit.softmax(-2)), n_pos)
        elif norm == "row":
            W_pos, W_neg = _cross(logit.softmax(-1), n_pos)
        elif norm == "none":
            K = logit.exp()
            W_pos, W_neg = K[:, :n_pos] / n_pos, K[:, n_pos:] / y_neg.shape[0]
        else:
            raise ValueError(norm)
        V = V + _drift(W_pos, W_neg, x, y_pos, y_neg)
    return V


def field_at(q, x, y_pos, taus=TAUS, norm: str = "double"):
    """V at arbitrary query points q, for a frozen batch (generated x, data y_pos): the drift one more
    generated sample would feel. Under the double softmax each query joins the column normalization
    of the batch rows. Differentiable in q."""
    n, n_pos = x.shape[0], y_pos.shape[0]
    cd = dict(compute_mode="donot_use_mm_for_euclid_dist")      # exact distances, for clean derivatives
    dq = torch.cdist(q, torch.cat([y_pos, x]), **cd)
    if norm == "double":
        dx = torch.cat([torch.cdist(x, y_pos, **cd),
                        torch.cdist(x, x, **cd) + 1e6 * torch.eye(n, dtype=x.dtype)], 1)
    V = torch.zeros_like(q)
    for tau in taus:
        lq = -dq / tau
        if norm == "double":
            col = torch.logsumexp(-dx / tau, 0)                       # per column, over the batch rows
            logA = 0.5 * (lq.log_softmax(-1) + lq - torch.logaddexp(col, lq))
            W_pos, W_neg = _cross(logA.exp(), n_pos)
        elif norm == "row":
            W_pos, W_neg = _cross(lq.softmax(-1), n_pos)
        else:
            K = lq.exp()
            W_pos, W_neg = K[:, :n_pos] / n_pos, K[:, n_pos:] / n
        V = V + _drift(W_pos, W_neg, q, y_pos, x)
    return V


def field_derivs(q, x, y_pos, taus=TAUS, norm: str = "double"):
    """V, curl (dVy/dx - dVx/dy) and divergence at q, with exact autograd derivatives, in float64."""
    q = q.detach().double().requires_grad_(True)
    V = field_at(q, x.detach().double(), y_pos.detach().double(), taus, norm)
    g0, = torch.autograd.grad(V[:, 0].sum(), q, retain_graph=True)   # dVx/d(x, y)
    g1, = torch.autograd.grad(V[:, 1].sum(), q)                      # dVy/d(x, y)
    return V.detach(), (g1[:, 0] - g0[:, 1]).detach(), (g0[:, 0] + g1[:, 1]).detach()


# ----------------------------------------------------------------- training
@dataclass(frozen=True)
class TrainConfig:
    dataset: str = "ring"
    seed: int = 0                   # sets the initial weights and the noise and data stream
    iters: int = 2000
    lr: float = 1e-3
    weight_decay: float = 0.01
    n: int = 256                    # generated batch, which is also the negatives
    n_pos: int = 256                # data batch
    taus: tuple = TAUS
    hidden: int = 256
    norm: str = "double"            # drift normalization used for training
    lam: float = 0.0                # Experiment A: weight of the transport cost E||f(eps) - eps||^2
    lam_anneal: bool = False        # decay lam linearly to 0 over the last 20% of training
    integrator: str = "euler"       # Experiment B: "heun" uses x + eta/2 (V(x) + V(x + eta V(x)))
    eta: float = 1.0


def train(cfg: TrainConfig, probes: torch.Tensor | None = None, snapshot_at=()) -> dict:
    """Train a generator with the drifting loss E||f(eps) - stopgrad(f(eps) + V)||^2 (+ lam E||f(eps) - eps||^2).

    Returns a dict with
      model:     the trained generator;
      v2:        E||V||^2 of the batch at every iteration;
      traj:      f(probes) after every iteration, shape [iters + 1, P, 2] (if probes are given);
      snapshots: {iteration: {"batch", "data", "model"}} at the requested iterations: the generated
                 batch, the data batch and a copy of the generator, before that iteration's update.
    """
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    f = make_generator(cfg.hidden)
    opt = torch.optim.AdamW(f.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    out = {"v2": [], "snapshots": {}}
    traj = []
    if probes is not None:
        with torch.no_grad():
            traj.append(f(probes))
    for it in range(1, cfg.iters + 1):
        eps = torch.randn(cfg.n, 2, generator=g)
        y_pos = sample_data(cfg.dataset, cfg.n_pos, g)
        x = f(eps)
        xd = x.detach()
        if it in snapshot_at:
            out["snapshots"][it] = {"batch": xd.clone(), "data": y_pos.clone(), "model": copy.deepcopy(f)}
        with torch.no_grad():
            V = compute_V(xd, y_pos, xd, cfg.taus, cfg.norm)            # the batch is its own negatives
            if cfg.integrator == "heun":
                D = 0.5 * cfg.eta * (V + compute_V(xd + cfg.eta * V, y_pos, xd, cfg.taus, cfg.norm))
            else:
                D = cfg.eta * V
        lam = cfg.lam * (min(1.0, (cfg.iters - it) / (0.2 * cfg.iters)) if cfg.lam_anneal else 1.0)
        loss = ((x - (xd + D)) ** 2).sum(-1).mean()
        if lam:
            loss = loss + lam * ((x - eps) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        out["v2"].append(float((V ** 2).sum(-1).mean()))
        if probes is not None:
            with torch.no_grad():
                traj.append(f(probes))
    out["model"] = f
    if probes is not None:
        out["traj"] = torch.stack(traj).numpy()
    return out


# ----------------------------------------------------------------- metrics
def w2sq_assign(a, b) -> tuple[float, np.ndarray]:
    """Squared 2-Wasserstein distance between equal-size point sets (exact optimal assignment),
    and the assignment: a[i] is matched to b[perm[i]]."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean()), c


def w2(a, b) -> float:
    return math.sqrt(w2sq_assign(a, b)[0])


def mmd2(a, b, sigmas=(0.1, 0.3, 1.0)) -> float:
    """Unbiased squared MMD with a sum of RBF kernels."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()

    def k(u, v):
        d2 = torch.cdist(u, v) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)
    n, m = len(a), len(b)
    kaa, kbb = k(a, a), k(b, b)
    return float((kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1))
                 + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * k(a, b).mean())


def transport(eps, x) -> float:
    """E||f(eps) - eps||^2: how far the map moves the noise."""
    return float(((torch.as_tensor(x) - torch.as_tensor(eps)) ** 2).sum(-1).mean())


def ot_gap(eps, x) -> float:
    """Share of the map's transport that is unnecessary: (transport - W2^2(eps, x)) / transport.
    0 means the map is the optimal transport from these noise points to its own outputs."""
    t = transport(eps, x)
    return (t - w2sq_assign(eps, x)[0]) / t


def crossings(a, b) -> int:
    """Number of pairs among the segments a_i -> b_i that cross (an OT plan has few)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    i, j = np.triu_indices(len(a), 1)

    def orient(p, q, r):
        return np.sign((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]))
    return int(((orient(a[i], b[i], a[j]) * orient(a[i], b[i], b[j]) < 0) &
                (orient(a[j], b[j], a[i]) * orient(a[j], b[j], b[i]) < 0)).sum())


def map_disagreement(a, b, seed: int = 0) -> float:
    """How different two maps are on the same inputs: E||a_i - b_i||^2 / E||a_i - b_perm(i)||^2.
    0 = the same map; about 1 = no more alike than a random pairing of their outputs."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    perm = np.random.default_rng(seed).permutation(len(b))
    return float(((a - b) ** 2).sum(-1).mean() / ((a - b[perm]) ** 2).sum(-1).mean())


# ----------------------------------------------------------------- trajectories
def moving_average(p: np.ndarray, window: int) -> np.ndarray:
    """Moving average along axis 0 (the 'valid' part)."""
    c = np.cumsum(np.concatenate([np.zeros((1,) + p.shape[1:]), p]), axis=0)
    return (c[window:] - c[:-window]) / window


def coherence(sm: np.ndarray) -> np.ndarray:
    """|net signed area swept around the mean| / total unsigned area, per trajectory (sm: [T, P, 2]).
    1 = steady rotation in one direction; near 0 = no preferred direction."""
    r = sm[:-1] - sm.mean(0)
    d = np.diff(sm, axis=0)
    cross = r[..., 0] * d[..., 1] - r[..., 1] * d[..., 0]
    return np.abs(cross.sum(0)) / (np.abs(cross).sum(0) + 1e-30)


def circulation_test(traj: np.ndarray, start: int, window: int = 50, n_perm: int = 200, seed: int = 0) -> dict:
    """Do the probes orbit? Coherence of each smoothed late trajectory, against a null that keeps each
    probe's own steps in random order (same step sizes and net displacement, no temporal structure)."""
    p = traj[start:]                                            # [T, P, 2]
    obs = coherence(moving_average(p, window))
    rng = np.random.default_rng(seed)
    steps = np.diff(p, axis=0)
    null = np.empty((n_perm, p.shape[1]))
    for i in range(n_perm):
        perm = np.stack([rng.permutation(len(steps)) for _ in range(p.shape[1])], 1)
        q = np.concatenate([p[:1], p[:1] + np.cumsum(np.take_along_axis(steps, perm[..., None], axis=0), axis=0)])
        null[i] = coherence(moving_average(q, window))
    pval = (1 + (null >= obs).sum(0)) / (n_perm + 1)
    return {"coherence": float(obs.mean()), "null": float(null.mean()), "frac_significant": float((pval < 0.05).mean())}
