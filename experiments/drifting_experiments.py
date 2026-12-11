#!/usr/bin/env python
"""Drifting Models on 2D toy data (Deng et al., "Generative Modeling via Drifting").

Implements docs/proposal.md: the baseline (section 0), Experiment A (transport-cost
penalty) and Experiment B (curl diagnostics and damping). docs/PLAN.md fixes the metrics
and decision rules; docs/RESULTS.md reports the outcome. Run from the repository root:

    python experiments/drifting_experiments.py baseline              # 5-seed baseline table
    python experiments/drifting_experiments.py sweep a --workers 8   # Experiment A runs
    python experiments/drifting_experiments.py sweep b --workers 8   # Experiment B runs
    python experiments/drifting_experiments.py report all            # tables and figures in results/

Every run is cached in results/runs/ (JSON + NPZ per variant, dataset and seed), so
an interrupted sweep resumes and Experiments A and B share the baseline runs.
Choices not fixed by the proposal are marked "choice:".
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

DATASETS = ("bimodal", "ring", "swissroll")
CHIRAL_SETS = ("pinwheel", "pinwheel-mirror", "swissroll-mirror")   # Experiment C (PLAN.md amendment 9)
TAUS = (0.05, 0.1, 0.2)                 # multi-temperature baseline (see PLAN.md)
EVAL_SEED, PROBE_SEED = 10_000, 20_000  # fixed evaluation sets, shared by every run
N_PROBES, N_ARROWS, N_SUPPORT = 20, 100, 1000
SNAP_ITERS = (100, 500, 1500)
NORMS = ("double", "row", "none")
RUNS = Path("results/runs")


# ----------------------------------------------------------------- data
def sample_data(name: str, n: int, g: torch.Generator) -> torch.Tensor:
    """choice: scales put the data at radius ~2-3, comparable to the N(0, I) noise."""
    if name.endswith("-mirror"):  # Experiment C: mirror image (y -> -y), same distances, opposite handedness
        return sample_data(name[: -len("-mirror")], n, g) * torch.tensor([1.0, -1.0])
    if name == "pinwheel":      # Experiment C: 5 curved arms (chiral, isotropic covariance), radius ~1.6
        r = 1.0 + 0.3 * torch.randn(n, generator=g)
        t = 0.05 * torch.randn(n, generator=g)
        ang = 2 * math.pi * torch.randint(0, 5, (n,), generator=g) / 5 + 0.25 * torch.exp(r)
        return 1.6 * torch.stack([r * ang.cos() - t * ang.sin(), r * ang.sin() + t * ang.cos()], 1)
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


def make_generator(hidden: int = 256) -> nn.Module:
    """4 linear layers, SiLU: 2 -> h -> h -> h -> 2."""
    return nn.Sequential(nn.Linear(2, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, 2))


# ----------------------------------------------------------------- drifting field
def _cross(A: torch.Tensor, n_pos: int):
    """Cross-sum weights: W_pos = A_pos * sum(A_neg), W_neg = A_neg * sum(A_pos) (per row)."""
    A_pos, A_neg = A[:, :n_pos], A[:, n_pos:]
    return A_pos * A_neg.sum(1, keepdim=True), A_neg * A_pos.sum(1, keepdim=True)


def _drift(W_pos, W_neg, q, y_pos, y_neg):
    """sum_j W_pos (y_pos_j - q) - sum_j W_neg (y_neg_j - q). With cross-sum weights the row sums
    of W_pos and W_neg are equal, so this is exactly W_pos y_pos - W_neg y_neg (proposal.md)."""
    return (W_pos @ y_pos - W_pos.sum(1, keepdim=True) * q) - (W_neg @ y_neg - W_neg.sum(1, keepdim=True) * q)


def compute_V(x, y_pos, y_neg, taus=TAUS, norm: str = "double", mask_self: bool = True):
    """Drifting field at the batch points x (proposal.md section 0).

    Laplacian-kernel logits -||x - y|| / tau over the concatenated [y_pos, y_neg] columns.
    norm = "double": A = sqrt(softmax_row * softmax_col), the proposal's baseline;
           "row":    A = softmax_row only;
           "none":   unnormalized kernel, k / N per side, a sum of radial (curl-free) fields.
    In training y_neg is x itself, so mask_self removes the self pairs. choice: with several
    temperatures the fields are summed.
    norm = "none-m" (Experiment C): the unnormalized field rescaled, by one scalar per batch, to the
           double-softmax field's RMS. Still curl-free, but the same size as the baseline's drift.
    """
    if norm == "none-m":
        Vn = compute_V(x, y_pos, y_neg, taus, "none", mask_self)
        Vd = compute_V(x, y_pos, y_neg, taus, "double", mask_self)
        return Vn * (Vd.pow(2).sum(-1).mean().sqrt() / Vn.pow(2).sum(-1).mean().sqrt().clamp_min(1e-30))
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
    """V at query points q for a frozen batch state (generated batch x, data batch y_pos): the drift
    one more generated sample would feel. For the double softmax, each query joins the column
    normalization of the batch rows. Differentiable in q."""
    n, n_pos = x.shape[0], y_pos.shape[0]
    cd = dict(compute_mode="donot_use_mm_for_euclid_dist")
    ys = torch.cat([y_pos, x])
    dq = torch.cdist(q, ys, **cd)
    if norm == "double":
        dx = torch.cat([torch.cdist(x, y_pos, **cd),
                        torch.cdist(x, x, **cd) + 1e6 * torch.eye(n, dtype=x.dtype)], 1)
    V = torch.zeros_like(q)
    for tau in taus:
        lq = -dq / tau
        if norm == "double":
            col = torch.logsumexp(-dx / tau, 0)                       # per column, over batch rows
            logA = 0.5 * (lq.log_softmax(-1) + lq - torch.logaddexp(col, lq))
            W_pos, W_neg = _cross(logA.exp(), n_pos)
        elif norm == "row":
            W_pos, W_neg = _cross(lq.softmax(-1), n_pos)
        else:
            K = lq.exp()
            W_pos, W_neg = K[:, :n_pos] / n_pos, K[:, n_pos:] / n
        V = V + _drift(W_pos, W_neg, q, y_pos, x)
    return V


def field_derivs(q, x, y_pos, taus=TAUS, norm="double"):
    """V, curl dVy/dx - dVx/dy and divergence at q, with exact (autograd) derivatives, float64."""
    q = q.detach().double().requires_grad_(True)
    V = field_at(q, x.detach().double(), y_pos.detach().double(), taus, norm)
    g0, = torch.autograd.grad(V[:, 0].sum(), q, retain_graph=True)   # dVx/d(x, y)
    g1, = torch.autograd.grad(V[:, 1].sum(), q)                      # dVy/d(x, y)
    return V.detach(), (g1[:, 0] - g0[:, 1]).detach(), (g0[:, 0] + g1[:, 1]).detach()


def rms(a) -> float:
    return float(torch.sqrt((a ** 2).mean()))


def sdiv(a: float, b: float) -> float:
    """a / b, NaN when b is 0 (e.g. a diverged run whose samples are far from all data)."""
    return a / b if b else float("nan")


# ----------------------------------------------------------------- metrics
def w2sq_assign(a, b) -> tuple[float, np.ndarray]:
    """Squared 2-Wasserstein distance between equal-size empirical sets, and the optimal pairing."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean()), c


def w2(a, b) -> float:
    return math.sqrt(w2sq_assign(a, b)[0])


def mmd2(a, b, sigmas=(0.1, 0.3, 1.0)) -> float:
    """Unbiased squared MMD, sum of RBF kernels. choice: bandwidths span mode width to mode spacing."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()

    def k(u, v):
        d2 = torch.cdist(u, v) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)
    n, m = len(a), len(b)
    kaa, kbb = k(a, a), k(b, b)
    return float((kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1))
                 + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * k(a, b).mean())


def crossings(a, b) -> int:
    """Number of pairs among the segments a_i -> b_i that properly intersect."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    i, j = np.triu_indices(len(a), 1)

    def orient(p, q, r):
        return np.sign((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]))
    return int(((orient(a[i], b[i], a[j]) * orient(a[i], b[i], b[j]) < 0) &
                (orient(a[j], b[j], a[i]) * orient(a[j], b[j], b[i]) < 0)).sum())


def eval_set(dataset: str, n: int = 2000) -> dict:
    """Fixed noise, two independent real sets (the second gives the W2 floor), probe and arrow noise."""
    g = torch.Generator().manual_seed(EVAL_SEED)
    ev = {"eps": torch.randn(n, 2, generator=g), "real": sample_data(dataset, n, g),
          "real2": sample_data(dataset, n, g)}
    gp = torch.Generator().manual_seed(PROBE_SEED)
    ev["probes"] = torch.randn(N_PROBES, 2, generator=gp)
    ev["arrows"] = torch.randn(N_ARROWS, 2, generator=gp)
    ev["support"] = torch.randn(N_SUPPORT, 2, generator=gp)
    lo, hi = ev["real"].min(0).values - 0.75, ev["real"].max(0).values + 0.75
    gx, gy = torch.meshgrid(torch.linspace(lo[0], hi[0], 40), torch.linspace(lo[1], hi[1], 40), indexing="xy")
    ev["grid"] = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
    return ev


def references(dataset: str) -> dict:
    """Per-dataset reference values that no generator can beat (or that an OT map would reach)."""
    ev = eval_set(dataset)
    gr = torch.Generator().manual_seed(EVAL_SEED + 1)
    real_arrows = sample_data(dataset, N_ARROWS, gr)
    _, perm = w2sq_assign(ev["arrows"], real_arrows)
    return {"w2_floor": w2(ev["real"], ev["real2"]),
            "mmd2_floor": mmd2(ev["real"], ev["real2"]),
            "ot_noise_data": w2sq_assign(ev["eps"], ev["real"])[0],     # min E||T(eps) - eps||^2
            "ot_plan_crossings": crossings(ev["arrows"], real_arrows[perm])}


def evaluate(f: nn.Module, ev: dict, full: bool = False) -> dict:
    eps = ev["eps"]
    dev = next(f.parameters()).device
    with torch.no_grad():
        x = f(eps.to(dev)).cpu()
    if not torch.isfinite(x).all() or x.abs().max() > 1e4:      # diverged: report NaN, don't crash
        keys = ["w2", "mmd2", "transport", "jac_frob2"] + (["ot_gap", "ot_gap_rel", "map_asym", "jac_skew",
                                                            "crossings"] if full else [])
        return {k: float("nan") for k in keys}
    J = torch.func.vmap(torch.func.jacrev(f))(eps.to(dev)).detach().cpu()   # [n, 2, 2], exact since d = 2
    out = {"w2": w2(x, ev["real"]), "mmd2": mmd2(x, ev["real"]),
           "transport": float(((x - eps) ** 2).sum(-1).mean()),          # E||f(eps) - eps||^2
           "jac_frob2": float((J ** 2).sum((1, 2)).mean())}              # E||df/deps||_F^2
    if full:
        ot_self = w2sq_assign(eps, x)[0]   # cheapest way to move these noise points onto f's own outputs
        out["ot_gap"] = out["transport"] - ot_self
        out["ot_gap_rel"] = sdiv(out["ot_gap"], out["transport"])
        out["map_asym"] = float((2 * (J[:, 0, 1] - J[:, 1, 0]) ** 2).mean() / (J ** 2).sum((1, 2)).mean())
        # Experiment C: signed tilt, E[J21 - J12] / sqrt(2 E||J||_F^2); sin(phi) for a scaled rotation by phi
        out["jac_skew"] = float((J[:, 1, 0] - J[:, 0, 1]).mean() / (2 * (J ** 2).sum((1, 2)).mean()).sqrt())
        with torch.no_grad():
            out["crossings"] = crossings(ev["arrows"], f(ev["arrows"].to(dev)).cpu())
    return out


def path_metrics(traj: np.ndarray, start: int, window: int = 50) -> dict:
    """Mean over probes of the path length from iteration `start` on: raw, after a moving average
    of `window` iterations (removes minibatch jitter), and the net displacement."""
    p = traj[start:]
    raw = np.linalg.norm(np.diff(p, axis=0), axis=-1).sum(0)
    smooth = np.linalg.norm(np.diff(moving_average(p, window), axis=0), axis=-1).sum(0)
    net = np.linalg.norm(p[-1] - p[0], axis=-1)
    return {"path_raw": float(raw.mean()), "path_smooth": float(smooth.mean()), "path_net": float(net.mean())}


def moving_average(p: np.ndarray, window: int) -> np.ndarray:
    """Moving average along axis 0 ('valid' part), any trailing shape."""
    c = np.cumsum(np.concatenate([np.zeros((1,) + p.shape[1:]), p]), axis=0)
    return (c[window:] - c[:-window]) / window


def coherence(sm: np.ndarray) -> np.ndarray:
    """|signed area swept around the mean| / unsigned area, per trajectory (sm: [T, ..., 2]).
    1 = steady rotation in one sense, ~0 = no preferred sense (random walk, back-and-forth)."""
    r = sm[:-1] - sm.mean(0)
    d = np.diff(sm, axis=0)
    cross = r[..., 0] * d[..., 1] - r[..., 1] * d[..., 0]
    return np.abs(cross.sum(0)) / (np.abs(cross).sum(0) + 1e-30)


def circulation_stats(traj: np.ndarray, start: int, window: int = 50, n_perm: int = 200, seed: int = 0) -> dict:
    """Exploratory (added after the sweep, see PLAN.md amendment 5). Coherence of each probe's smoothed
    late trajectory against a null that keeps the same raw steps in random order (same step sizes and
    net displacement, no temporal structure), smoothed the same way."""
    p = traj[start:]                                            # [T, P, 2]
    obs = coherence(moving_average(p, window))                  # [P]
    rng = np.random.default_rng(seed)
    steps = np.diff(p, axis=0)
    null = np.empty((n_perm, p.shape[1]))
    for i in range(n_perm):
        perm = np.stack([rng.permutation(len(steps)) for _ in range(p.shape[1])], 1)   # [T-1, P]
        shuffled = np.take_along_axis(steps, perm[..., None], axis=0)
        q = np.concatenate([p[:1], p[:1] + np.cumsum(shuffled, axis=0)])
        null[i] = coherence(moving_average(q, window))
    pval = (1 + (null >= obs).sum(0)) / (n_perm + 1)
    return {"coh": float(obs.mean()), "coh_null": float(null.mean()), "frac_sig": float((pval < 0.05).mean())}


# ----------------------------------------------------------------- training
@dataclass(frozen=True)
class Config:
    name: str = "base"
    dataset: str = "ring"
    seed: int = 0
    iters: int = 2000
    lr: float = 1e-3
    weight_decay: float = 0.01      # choice: AdamW default
    n: int = 256                    # generated batch; also N_neg, since y_neg = x
    n_pos: int = 256                # data batch
    taus: tuple = TAUS
    hidden: int = 256
    norm: str = "double"            # drift normalization used for training
    lam: float = 0.0                # Exp A: transport-cost weight
    lam_anneal: bool = False        # Exp A: decay lam linearly to 0 over the last 20%
    integrator: str = "euler"       # Exp B: "euler" or "heun"
    eta: float = 1.0                # Exp B: step size inside the drift target
    ema_beta: float = 0.0           # Exp B: EMA-target weight
    ema_sign: int = -1              # -1: target pulled toward the EMA output; +1: proposal's literal sign
    ema_decay: float = 0.99         # choice: EMA time constant ~100 iterations
    ema_match: bool = False         # rescale the EMA term to the drift's RMS (PLAN.md amendment 3)
    eval_every: int = 100
    snaps: bool = True              # Phase-1 field diagnostics at SNAP_ITERS
    device: str = "cpu"             # training device; data, noise and evaluation stay on the CPU
    eval_ema: bool = False          # control: train as usual, evaluate EMA weights (decay ema_decay)
    lam_match: float = 0.0          # kappa: scale-free transport penalty, a target shift of kappa x RMS(drift)
    lam_stop: float = 0.0           # lambda = 0 for this final fraction of training (train with, then without)


def diagnose(xd, y_pos, ev, f, taus) -> tuple[dict, dict]:
    """Curl/divergence of the three normalizations for one frozen batch state (xd, y_pos on the CPU)."""
    with torch.no_grad():
        sup = f(ev["support"].to(next(f.parameters()).device)).cpu()
    stats, arrays = {}, {}
    for norm in NORMS:
        Vg, cg, dg = field_derivs(ev["grid"], xd, y_pos, taus, norm)
        _, cs, ds = field_derivs(sup, xd, y_pos, taus, norm)
        stats[norm] = {"ratio_grid": sdiv(rms(cg), rms(dg)), "ratio_support": sdiv(rms(cs), rms(ds)),
                       "curl_support": rms(cs), "div_support": rms(ds)}
        arrays[f"{norm}_V"], arrays[f"{norm}_curl"] = Vg.float().numpy(), cg.float().numpy()
    return stats, arrays


def train(cfg: Config) -> tuple[dict, dict]:
    torch.manual_seed(cfg.seed)                             # model init: same for every variant
    g = torch.Generator().manual_seed(cfg.seed)             # noise and data stream: same for every variant
    dev = torch.device(cfg.device)
    f = make_generator(cfg.hidden).to(dev)
    f_ema = copy.deepcopy(f).requires_grad_(False) if (cfg.ema_beta or cfg.eval_ema) else None
    fe = f_ema if cfg.eval_ema else f                       # the model that is evaluated and probed
    opt = torch.optim.AdamW(f.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ev = eval_set(cfg.dataset)
    probes = ev["probes"].to(dev)
    hist = {"v2": [], "eval": [{"iter": 0, **evaluate(fe, ev)}], "snaps": {}}
    arrays = {}
    with torch.no_grad():
        traj = [fe(probes).cpu()]
    for it in range(1, cfg.iters + 1):
        eps = torch.randn(cfg.n, 2, generator=g).to(dev)
        y_pos = sample_data(cfg.dataset, cfg.n_pos, g).to(dev)
        x = f(eps)
        xd = x.detach()
        if cfg.snaps and it in SNAP_ITERS:
            st, arr = diagnose(xd.cpu(), y_pos.cpu(), ev, f, cfg.taus)
            hist["snaps"][str(it)] = st
            arrays.update({f"snap{it}_{k}": v for k, v in arr.items()})
            arrays[f"snap{it}_batch"] = xd.cpu().numpy()
        with torch.no_grad():
            V = compute_V(xd, y_pos, xd, cfg.taus, cfg.norm)
            if cfg.integrator == "heun":       # V at the predicted point, against the same y_pos and y_neg
                V2 = compute_V(xd + cfg.eta * V, y_pos, xd, cfg.taus, cfg.norm)
                D = 0.5 * cfg.eta * (V + V2)
            else:
                D = cfg.eta * V
            if cfg.ema_beta:
                E = cfg.ema_sign * (xd - f_ema(eps))
                if cfg.ema_match:   # same RMS as the drift, so beta is the share of the target it gets
                    e_rms = float(E.pow(2).sum(-1).mean().sqrt())
                    E = E * (float(D.pow(2).sum(-1).mean().sqrt()) / e_rms) if e_rms > 1e-12 else E * 0
                D = (1 - cfg.ema_beta) * D + cfg.ema_beta * E
            if cfg.lam_match:   # same direction as the lambda penalty's gradient, scaled to the drift's size
                T = xd - eps
                D = D - cfg.lam_match * sdiv(float(D.pow(2).sum(-1).mean().sqrt()),
                                             float(T.pow(2).sum(-1).mean().sqrt())) * T
        lam = cfg.lam * (min(1.0, (cfg.iters - it) / (0.2 * cfg.iters)) if cfg.lam_anneal else 1.0)
        if cfg.lam_stop and it > (1 - cfg.lam_stop) * cfg.iters:
            lam = 0.0
        loss = ((x - (xd + D)) ** 2).sum(-1).mean()          # = E||x - stopgrad(x + D)||^2
        if lam:
            loss = loss + lam * ((x - eps) ** 2).sum(-1).mean()
        if not torch.isfinite(loss):              # diverged: stop, report NaN metrics
            hist["diverged_at"] = it
            hist["eval"].append({"iter": it, **evaluate(fe, ev, full=True)})
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            if f_ema is not None:
                for pe, p in zip(f_ema.parameters(), f.parameters()):
                    pe.lerp_(p, 1 - cfg.ema_decay)
            traj.append(fe(probes).cpu())
        hist["v2"].append(float((V ** 2).sum(-1).mean()))  # raw field, whatever the variant does with it
        if it % cfg.eval_every == 0 or it == cfg.iters:
            hist["eval"].append({"iter": it, **evaluate(fe, ev, full=(it == cfg.iters))})
    traj += [torch.full_like(traj[0], float("nan"))] * (cfg.iters + 1 - len(traj))
    traj = torch.stack(traj).numpy()
    final = hist["eval"][-1]
    final.update(path_metrics(traj, cfg.iters // 2))
    final["v2_late"] = float(np.mean(hist["v2"][-100:]))
    late = [e for e in hist["eval"] if e["iter"] >= 0.8 * cfg.iters]   # PLAN.md amendment 1
    final["w2_late"] = float(np.mean([e["w2"] for e in late]))
    final["mmd2_late"] = float(np.mean([e["mmd2"] for e in late]))
    with torch.no_grad():
        arrays.update(traj=traj, arrows_x=fe(ev["arrows"].to(dev)).cpu().numpy(),
                      gen=fe(ev["eps"].to(dev)).cpu().numpy())
    return {"config": asdict(cfg), "final": final, "history": hist}, arrays


# ----------------------------------------------------------------- cached, parallel runs
def stem(cfg: Config) -> Path:
    return RUNS / f"{cfg.name}__{cfg.dataset}__s{cfg.seed}"


def map_disagreement(a, b, seed: int = 0) -> float:
    """E||a_i - b_i||^2 / E||a_i - b_perm(i)||^2 for two maps evaluated on the same inputs."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    perm = np.random.default_rng(seed).permutation(len(b))
    return float(((a - b) ** 2).sum(-1).mean() / ((a - b[perm]) ** 2).sum(-1).mean())


def run_path(cfg: Config, ext: str) -> Path:
    """Run file path. Appends the extension: names like 'heun-eta0.5' contain dots, so
    Path.with_suffix would cut them (that bug made variants overwrite each other once)."""
    return RUNS / f"{cfg.name}__{cfg.dataset}__s{cfg.seed}.{ext}"


def load_run(cfg: Config, arrays: bool = False):
    p = run_path(cfg, "json")
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    want = json.loads(json.dumps(asdict(cfg)))
    defaults = json.loads(json.dumps(asdict(Config())))
    # fields added after a run was made (e.g. device) must still hold their default value
    want = {k: v for k, v in want.items() if (k in res["config"] or v != defaults[k]) and k != "device"}
    if {k: v for k, v in res["config"].items() if k != "device"} != want:
        raise RuntimeError(f"{p} was made with a different config; delete it or rename the variant")
    if arrays:
        res["arrays"] = dict(np.load(run_path(cfg, "npz")))
    return res


def _run_job(cfg: Config) -> str:
    torch.set_num_threads(1)
    if load_run(cfg) is not None:
        return f"cached {stem(cfg).name}"
    t0 = time.time()
    res, arrays = train(cfg)
    res["seconds"] = time.time() - t0
    np.savez_compressed(run_path(cfg, "npz"), **arrays)
    run_path(cfg, "json").write_text(json.dumps(res))   # written last: marks the run complete
    fin = res["final"]
    return (f"{stem(cfg).name:40s} W2 {fin['w2']:.3f}  MMD2 {fin['mmd2']:.1e}  "
            f"gap {fin['ot_gap_rel']:.3f}  path~ {fin['path_smooth']:.3f}  {res['seconds']:.0f}s")


def run_all(cfgs: list[Config], workers: int):
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cfgs if load_run(c) is None]
    print(f"{len(cfgs)} runs, {len(cfgs) - len(todo)} cached, {len(todo)} to do on {workers} workers", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(_run_job, c) for c in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:                 # one failed run must not stop the sweep's reporting
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{k}/{len(todo)}] {msg}", flush=True)


def grid_of(variants, datasets, seeds, iters) -> list[Config]:
    return [Config(name=name, dataset=ds, seed=s, iters=iters, **kw)
            for name, kw in variants for ds in datasets for s in seeds]


# ----------------------------------------------------------------- statistics and tables
def paired(variant: list[float], base: list[float]) -> tuple[float, float]:
    """Mean paired difference and the half-width of its 95% t interval."""
    d = np.asarray(variant) - np.asarray(base)
    if len(d) < 2:
        return float(d.mean()), float("nan")
    return float(d.mean()), float(student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))


def collect(variants, datasets, seeds, iters) -> dict:
    """{(variant, dataset): [result per seed]}, all runs required."""
    out = {}
    for name, kw in variants:
        for ds in datasets:
            out[(name, ds)] = [load_run(Config(name=name, dataset=ds, seed=s, iters=iters, **kw)) for s in seeds]
    return out


def fmt(v: float, spec: str) -> str:
    return format(v, spec)


def metric_table(res, variants, datasets, metrics) -> str:
    """Mean ± sd over seeds; for non-base variants also the paired difference to base with its 95% CI.
    A difference whose CI excludes 0 is marked *."""
    head = "| variant | dataset | " + " | ".join(m[1] for m in metrics) + " |"
    lines = [head, "|" + "---|" * (2 + len(metrics))]
    for name, _ in variants:
        for ds in datasets:
            cells = []
            for key, _, spec in metrics:
                vals = [r["final"][key] for r in res[(name, ds)]]
                cell = f"{np.mean(vals):{spec}} ± {np.std(vals):{spec}}"
                if name != "base":
                    base = [r["final"][key] for r in res[("base", ds)]]
                    dm, hw = paired(vals, base)
                    star = "*" if abs(dm) > hw else ""
                    cell += f" (Δ {dm:+{spec}}{star})"
                cells.append(cell)
            lines.append(f"| {name} | {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------- plotting helpers
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRAY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9, "legend.frameon": False})
    return plt


def _grid(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42b2c"])


# ----------------------------------------------------------------- variants
A_VARIANTS = [("base", {})] + \
    [(f"lam{lam:.0e}", {"lam": lam}) for lam in (1e-4, 1e-3, 1e-2, 1e-1)] + \
    [(f"lam{lam:.0e}-anneal", {"lam": lam, "lam_anneal": True}) for lam in (1e-3, 1e-2, 1e-1)] + \
    [(f"kappa{k:g}", {"lam_match": k}) for k in (0.1, 0.3, 1.0)] + \
    [(f"lam{lam:.0e}-stop50", {"lam": lam, "lam_stop": 0.5}) for lam in (1e-2, 1e-1)]   # added after the sweeps

B_VARIANTS = [("base", {}),
              ("euler-eta0.5", {"eta": 0.5}),
              ("heun-eta0.5", {"integrator": "heun", "eta": 0.5}),
              ("heun-eta1", {"integrator": "heun", "eta": 1.0})] + \
    [(f"ema-{sd}-{'m' if m else 'raw'}-b{b:g}", {"ema_beta": b, "ema_sign": sg, "ema_match": m})
     for m in (False, True) for sd, sg in (("push", 1), ("pull", -1)) for b in (0.1, 0.3, 0.5)] + \
    [("norm-row", {"norm": "row"}), ("norm-none", {"norm": "none"})] + \
    [("base-emaeval", {"eval_ema": True})]   # control added after MNIST: EMA weights, no damping term


# Follow-up to B (added after Phase 1): 4x larger batches cut minibatch noise, and 3x longer training
# gives late-stage oscillations room to appear. Run with --iters 6000 --datasets ring swissroll --seeds 0 1 2.
BLONG_VARIANTS = [(f"{name}-n1024", {**kw, "n": 1024, "n_pos": 1024})
                  for name, kw in B_VARIANTS if name in ("base", "heun-eta1", "ema-pull-m-b0.3")]

# Experiment C, part C4 (PLAN.md amendment 9): is the leftover map tilt at lambda = 0.01 set by the data's
# handedness, and does a curl-free field of the same size remove it? Run by curl_toys.py.
SKEW_VARIANTS = [("skew-base", {"snaps": False}),
                 ("skew-lam1e-02", {"lam": 1e-2, "snaps": False}),
                 ("skew-nonem-lam1e-02", {"lam": 1e-2, "norm": "none-m", "snaps": False})]


def cmd_sweep(a):
    variants = {"a": A_VARIANTS, "b": B_VARIANTS, "all": A_VARIANTS + B_VARIANTS[1:],
                "blong": BLONG_VARIANTS, "skew": SKEW_VARIANTS}[a.which]
    if a.only:
        variants = [v for v in variants if v[0] in a.only]
    run_all([replace(c, device=a.device) for c in grid_of(variants, a.datasets, a.seeds, a.iters)], a.workers)


# ----------------------------------------------------------------- baseline
def cmd_baseline(a):
    cfgs = grid_of([("base", {})], a.datasets, a.seeds, a.iters)
    run_all(cfgs, a.workers)
    out = Path("results/baseline_final")
    out.mkdir(parents=True, exist_ok=True)
    res = collect([("base", {})], a.datasets, a.seeds, a.iters)
    refs = {ds: references(ds) for ds in a.datasets}
    metrics = [("w2_late", "W2 (late)", ".3f"), ("mmd2_late", "MMD² (late)", ".1e"), ("v2_late", "E‖V‖² (last 100)", ".1e"),
               ("transport", "transport", ".2f"), ("jac_frob2", "E‖J‖²_F", ".1f")]
    table = metric_table(res, [("base", {})], a.datasets, metrics)
    floors = "\n".join(f"- {ds}: W2 floor {refs[ds]['w2_floor']:.3f}, MMD² floor {refs[ds]['mmd2_floor']:.1e}"
                       for ds in a.datasets)
    (out / "summary.md").write_text(f"Multi-temperature baseline, taus {TAUS}, {len(a.seeds)} seeds.\n\n"
                                    f"{table}\n\nSampling floors (real vs real):\n{floors}\n")
    print(table)


# ----------------------------------------------------------------- reports
DS_COLOR = dict(zip(DATASETS, SERIES[:3]))


def _vals(res, name, ds, key):
    return [r["final"][key] for r in res[(name, ds)]]


def forest(ax, res, names, datasets, key, label, relative=False):
    """Paired difference to base (mean and 95% CI over seeds) per variant (rows) and dataset (colors)."""
    for i, name in enumerate(names):
        for k, ds in enumerate(datasets):
            v, b = np.array(_vals(res, name, ds, key)), np.array(_vals(res, "base", ds, key))
            if relative:
                v, b = 100 * v / b.mean(), 100 * b / b.mean()
            dm, hw = paired(v, b)
            y = i + (k - 1) * 0.22
            ax.errorbar(dm, y, xerr=hw, fmt="o", ms=4, c=DS_COLOR[ds], lw=1.2, capsize=0,
                        label=ds if i == 0 else None)
    ax.axvline(0, c=INK2, lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(label)
    _grid(ax)


def _lam_x(lam):
    return lam if lam > 0 else 1e-5


def arrows_panel(ax, eps, x, real, title):
    from matplotlib.collections import LineCollection
    ax.scatter(real[:, 0], real[:, 1], s=1, c="#dddddd", lw=0, zorder=0)
    ax.add_collection(LineCollection(np.stack([eps, x], 1), colors=SERIES[0], lw=0.6, alpha=0.55, zorder=1))
    ax.scatter(eps[:, 0], eps[:, 1], s=5, c=INK2, lw=0, zorder=2)
    ax.scatter(x[:, 0], x[:, 1], s=7, c=SERIES[0], lw=0, zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def report_a(seeds, datasets, iters, out: Path):
    res = collect(A_VARIANTS, datasets, seeds, iters)
    refs = {ds: references(ds) for ds in datasets}
    for (name, ds), rs in res.items():
        for r in rs:
            r["final"]["transport_ratio"] = r["final"]["transport"] / refs[ds]["ot_noise_data"]
    fit = [("w2_late", "W2 (late)", ".3f"), ("mmd2_late", "MMD² (late)", ".1e")]
    ot = [("ot_gap_rel", "OT gap / transport", ".3f"), ("transport_ratio", "transport / OT(noise→data)", ".2f"),
          ("jac_frob2", "E‖J‖²_F", ".1f"), ("map_asym", "map asymmetry", ".3f"), ("crossings", "crossings /4950", ".0f")]
    ref_lines = "\n".join(f"| {ds} | {refs[ds]['w2_floor']:.3f} | {refs[ds]['mmd2_floor']:.1e} | "
                          f"{refs[ds]['ot_noise_data']:.3f} | {refs[ds]['ot_plan_crossings']} |" for ds in datasets)
    text = (f"# Experiment A: transport-cost penalty ({len(seeds)} seeds, paired)\n\n"
            "Cells: mean ± sd over seeds; Δ = mean paired difference to `base` (same seed); "
            "* = its 95% t interval excludes 0.\n\n## Fit\n\n" + metric_table(res, A_VARIANTS, datasets, fit) +
            "\n\n## Map geometry\n\n" + metric_table(res, A_VARIANTS, datasets, ot) +
            "\n\n## References\n\n| dataset | W2 floor | MMD² floor | OT cost noise→data | crossings of exact OT plan |\n"
            "|---|---|---|---|---|\n" + ref_lines + "\n")
    lines = ["| variant | " + " | ".join(datasets) + " |", "|---|" + "---|" * len(datasets)]
    for name, kw in A_VARIANTS:
        cells = []
        for ds in datasets:
            gens = [np.load(run_path(Config(name=name, dataset=ds, seed=s, iters=iters, **kw), "npz"))["gen"]
                    for s in seeds]
            d = [map_disagreement(gens[i], gens[j]) for i in range(len(gens)) for j in range(i + 1, len(gens))]
            cells.append(f"{np.mean(d):.3f} ± {np.std(d):.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text += ("\n## Cross-seed map agreement (added after the sweep; exploratory)\n\n"
             "Map disagreement between two seeds: E‖f_s(ε) − f_s'(ε)‖² over the 2,000 evaluation noise points, "
             "divided by the same quantity with one side shuffled (0 = the same map, 1 = unrelated maps). "
             "Drift alone does not pin down the map, so its seeds should disagree; the OT map is unique, so a "
             "penalty that selects it should make seeds agree. Mean ± sd over the 10 seed pairs.\n\n"
             + "\n".join(lines) + "\n")
    (out / "exp_a_summary.md").write_text(text)

    plt = _plt()
    lams = [0, 1e-4, 1e-3, 1e-2, 1e-1]
    names = ["base"] + [f"lam{l:.0e}" for l in lams[1:]]
    fig = plt.figure(figsize=(13, 13.5))
    gs = fig.add_gridspec(5, 6, height_ratios=[1, 1, 1, 1.05, 1.25], hspace=0.45, wspace=0.12, top=0.95)
    for i, ds in enumerate(datasets):
        ev = eval_set(ds)
        real = ev["real"].numpy()
        for j, (lam, name) in enumerate(zip(lams, names)):
            r = load_run(Config(name=name, dataset=ds, seed=seeds[0], iters=iters,
                                **dict(A_VARIANTS)[name]), arrays=True)
            fin = r["final"]
            arrows_panel(fig.add_subplot(gs[i, j]), ev["arrows"].numpy(), r["arrays"]["arrows_x"], real,
                         f"λ = {lam:g}   gap {fin['ot_gap_rel']:.2f}\nW2 {fin['w2_late']:.2f}   "
                         f"crossings {fin['crossings']}")
        gr = torch.Generator().manual_seed(EVAL_SEED + 1)
        ra = sample_data(ds, N_ARROWS, gr)
        _, perm = w2sq_assign(ev["arrows"], ra)
        ax = fig.add_subplot(gs[i, 5])
        arrows_panel(ax, ev["arrows"].numpy(), ra[perm].numpy(), real,
                     f"exact OT plan (reference)\ncrossings {refs[ds]['ot_plan_crossings']}")
        fig.axes[-6].set_ylabel(ds, fontsize=10, color=INK)
    panels = [("w2_late", "W2, late average (lower = better fit)"),
              ("ot_gap_rel", "OT gap / transport (0 = OT map)"),
              ("transport_ratio", "transport / OT cost noise→data"),
              ("jac_frob2", "E‖∂f/∂ε‖²_F")]
    row = gs[3, :].subgridspec(1, 4, wspace=0.3)
    for j, (key, label) in enumerate(panels):
        ax = fig.add_subplot(row[0, j])
        for ds in datasets:
            m = [np.mean(_vals(res, n, ds, key)) for n in names]
            s = [np.std(_vals(res, n, ds, key)) for n in names]
            ax.errorbar([_lam_x(l) for l in lams], m, yerr=s, c=DS_COLOR[ds], marker="o", ms=4, lw=1.6,
                        capsize=0, label=ds)
            an = [f"lam{l:.0e}-anneal" for l in lams[2:]]
            ma = [np.mean(_vals(res, n, ds, key)) for n in an]
            ax.plot([l * 1.3 for l in lams[2:]], ma, ls="none", marker="o", ms=5, mfc="white", mec=DS_COLOR[ds],
                    mew=1.3, label=f"{ds}, annealed" if j == 0 else None)
        if key == "w2_late":
            for ds in datasets:
                ax.axhline(refs[ds]["w2_floor"], c=DS_COLOR[ds], lw=0.8, ls=":")
        if key == "transport_ratio":
            ax.axhline(1, c=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([_lam_x(l) for l in lams], ["0"] + [f"{l:.0e}" for l in lams[1:]])
        ax.set_xlabel("λ")
        ax.set_title(label, fontsize=8.5)
        _grid(ax)
        if j == 0:
            ax.legend(fontsize=7, ncol=2, loc="upper left")
    an_names = [n for n, _ in A_VARIANTS if n != "base"]
    ax = fig.add_subplot(gs[4, 0:3])
    forest(ax, res, an_names, datasets, "ot_gap_rel", "Δ OT gap / transport vs λ = 0 (paired, 95% CI)")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax = fig.add_subplot(gs[4, 3:6])
    forest(ax, res, an_names, datasets, "w2_late", "Δ W2 (late) vs λ = 0 (paired, 95% CI)")
    ax.set_yticklabels([])
    fig.suptitle("Experiment A: transport-cost penalty. Arrows: 100 fixed noise points ε → f(ε), seed "
                 f"{seeds[0]}; grey: data. Curves: mean ± sd over {len(seeds)} seeds; dotted: W2 floor; "
                 "hollow: λ annealed to 0 over the last 20%", fontsize=9.5, color=INK, y=0.995)
    fig.savefig(out / "exp_a_transport.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return res, refs


def report_b(seeds, datasets, iters, out: Path, show=("base", "heun-eta1", "ema-pull-m-b0.1", "norm-none")):
    res = collect(B_VARIANTS, datasets, seeds, iters)
    for (name, ds), rs in res.items():           # exploratory circulation coherence (PLAN.md amendment 5)
        for s, r in zip(seeds, rs):
            traj = np.load(run_path(Config(name=name, dataset=ds, seed=s, iters=iters,
                                           **dict(B_VARIANTS)[name]), "npz"))["traj"]
            r["final"].update(circulation_stats(traj, iters // 2, n_perm=100, seed=s))
    # Phase 1 table: curl/div ratios of the three normalizations, on the base runs' states
    lines = ["| dataset | iteration | " + " | ".join(f"{n}: support | {n}: grid" for n in NORMS) + " |",
             "|---|---|" + "---|" * (2 * len(NORMS))]
    for ds in datasets:
        for it in SNAP_ITERS:
            cells = []
            for n in NORMS:
                for where in ("support", "grid"):
                    v = [r["history"]["snaps"][str(it)][n][f"ratio_{where}"] for r in res[("base", ds)]]
                    cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
            lines.append(f"| {ds} | {it} | " + " | ".join(cells) + " |")
    phase1 = "\n".join(lines)
    fit = [("w2_late", "W2 (late)", ".3f"), ("mmd2_late", "MMD² (late)", ".1e"),
           ("v2_late", "E‖V‖² (last 100)", ".1e")]
    paths = [("path_smooth", "path, smoothed", ".3f"), ("path_raw", "path, raw", ".2f"),
             ("path_net", "net displacement", ".3f"), ("coh", "circulation coherence", ".3f"),
             ("coh_null", "coherence, shuffled-step null", ".3f"), ("frac_sig", "probes with p < 0.05", ".2f")]
    text = (f"# Experiment B: curl diagnostics and damping ({len(seeds)} seeds, paired)\n\n"
            "## Phase 1: RMS(curl) / RMS(div) of the field induced by the same batch state\n\n"
            "Measured on the base runs at fresh generated samples (`support`) and on a 40×40 grid (`grid`), "
            "with exact derivatives. `none` is curl-free by construction (a check of the code).\n\n" + phase1 +
            "\n\n## Phase 2: fit\n\nCells: mean ± sd over seeds; Δ = mean paired difference to `base`; "
            "* = its 95% t interval excludes 0.\n\n" + metric_table(res, B_VARIANTS, datasets, fit) +
            "\n\n## Phase 2: late probe paths (iterations 1,000-2,000, mean over 20 probes)\n\n" +
            metric_table(res, B_VARIANTS, datasets, paths) + "\n")
    (out / "exp_b_summary.md").write_text(text)

    plt = _plt()
    cmap = diverging_cmap()
    fig = plt.figure(figsize=(14, 17))
    gs = fig.add_gridspec(5, 5, height_ratios=[1.1, 1.1, 0.95, 1.0, 0.95], hspace=0.42, wspace=0.28, top=0.96)
    ds_map = "ring" if "ring" in datasets else datasets[0]
    ev = eval_set(ds_map)
    r0 = load_run(Config(dataset=ds_map, seed=seeds[0], iters=iters), arrays=True)
    arr = r0["arrays"]
    lo, hi = ev["grid"].min(0).values.numpy(), ev["grid"].max(0).values.numpy()
    G = ev["grid"].numpy()
    panels = [(100, "double"), (500, "double"), (1500, "double"), (500, "row"), (500, "none")]
    for j, (it, norm) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        curl, V = arr[f"snap{it}_{norm}_curl"], arr[f"snap{it}_{norm}_V"]
        st = r0["history"]["snaps"][str(it)][norm]
        div_rms = st["div_support"]
        im = ax.imshow((curl / div_rms).reshape(40, 40), origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]),
                       cmap=cmap, vmin=-2, vmax=2, aspect="equal", interpolation="nearest")
        sub = np.zeros(1600, bool)
        sub[np.arange(1600).reshape(40, 40)[::2, ::2].reshape(-1)] = True
        U = V[sub] / (np.linalg.norm(V[sub], axis=1, keepdims=True) + 1e-30)
        ax.quiver(G[sub, 0], G[sub, 1], U[:, 0], U[:, 1], color=INK, alpha=0.6, scale=28, width=0.004)
        b = arr[f"snap{it}_batch"]
        ax.scatter(b[:, 0], b[:, 1], s=1.5, c="#00b894", lw=0)
        ax.set_title(f"{norm} softmax, iter {it}\ncurl/div at samples {st['ratio_support']:.2f}"
                     if norm != "none" else f"unnormalized, iter {it}\ncurl/div {st['ratio_support']:.0e}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=fig.axes[-5:], fraction=0.015, pad=0.01)
    cb.set_label("curl / RMS(div at samples)", fontsize=8)
    for k, ds in enumerate(datasets):
        ax = fig.add_subplot(gs[1, k])
        for n, c in zip(NORMS, SERIES):
            m = [np.mean([r["history"]["snaps"][str(it)][n]["ratio_support"] for r in res[("base", ds)]]) for it in SNAP_ITERS]
            s = [np.std([r["history"]["snaps"][str(it)][n]["ratio_support"] for r in res[("base", ds)]]) for it in SNAP_ITERS]
            ax.errorbar(SNAP_ITERS, m, yerr=s, c=c, marker="o", ms=4, lw=1.6, capsize=0,
                        label={"double": "double softmax", "row": "row softmax", "none": "unnormalized"}[n])
        ax.set_title(f"{ds}: RMS curl / RMS div at samples", fontsize=8.5)
        ax.set_xlabel("iteration")
        ax.set_ylim(bottom=0)
        _grid(ax)
        if k == 0:
            ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 3:5])
    for ds in datasets:
        for where, ls in (("support", "-"), ("grid", "--")):
            m = [np.mean([r["history"]["snaps"][str(it)]["double"][f"ratio_{where}"] for r in res[("base", ds)]])
                 for it in SNAP_ITERS]
            ax.plot(SNAP_ITERS, m, c=DS_COLOR[ds], ls=ls, marker="o", ms=4, lw=1.4, label=f"{ds}, {where}")
    ax.set_title("double softmax: curl/div at samples (solid) vs over the whole grid (dashed)", fontsize=8.5)
    ax.set_xlabel("iteration")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, ncol=3)
    _grid(ax)
    names_f = [n for n, _ in B_VARIANTS if n != "base"]
    # probe trajectories, centred on each probe's late mean
    for j, name in enumerate(show):
        ax = fig.add_subplot(gs[2, j])
        rr = load_run(Config(name=name, dataset=ds_map, seed=seeds[0], iters=iters, **dict(B_VARIANTS)[name]),
                      arrays=True)
        tr = rr["arrays"]["traj"][iters // 2:]
        kern = np.ones(50) / 50
        for p in range(tr.shape[1]):
            c = tr[:, p] - tr[:, p].mean(0)
            sm = np.stack([np.convolve(c[:, d], kern, mode="valid") for d in range(2)], 1)
            ax.plot(c[:, 0], c[:, 1], c=SERIES[0], lw=0.3, alpha=0.25)
            ax.plot(sm[:, 0], sm[:, 1], c=SERIES[0], lw=1.0)
        ax.set_aspect("equal")
        lim = 0.4
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        fin = rr["final"]
        ax.set_title(f"{name}\nsmoothed path {fin['path_smooth']:.3f}, raw {fin['path_raw']:.2f}", fontsize=8)
        _grid(ax)
    ax = fig.add_subplot(gs[2, 4])
    ax.axis("off")
    ax.text(0, 0.95, f"Probe trajectories, {ds_map}, seed {seeds[0]},\niterations {iters // 2}-{iters}.\n"
            "Each of 20 probes is centred on its own\nlate mean. Faint: per-iteration positions\n"
            "(minibatch jitter). Dark: 50-iteration\nmoving average. Orbiting would show as\nclosed loops in the dark curves.",
            va="top", fontsize=8, color=INK2)
    # convergence curves
    for k, ds in enumerate(datasets):
        ax1 = fig.add_subplot(gs[3, k])
        ax2 = fig.add_subplot(gs[4, k])
        for name, c in zip(show, SERIES):
            rs = res[(name, ds)]
            v2 = np.array([r["history"]["v2"] for r in rs])
            kern = np.ones(25) / 25
            sm = np.exp(np.convolve(np.log(v2).mean(0), kern, mode="valid"))
            ax1.plot(np.arange(len(sm)) + 13, sm, c=c, lw=1.4, label=name)
            ev_it = [e["iter"] for e in rs[0]["history"]["eval"]]
            w = np.array([[e["w2"] for e in r["history"]["eval"]] for r in rs]).mean(0)
            ax2.plot(ev_it, w, c=c, lw=1.4, marker="o", ms=2.5)
        ax1.set_yscale("log")
        ax1.set_xlim(left=0)
        ax1.set_title(f"{ds}: E‖V‖² (25-it geo-mean)", fontsize=8.5)
        ax2.set_yscale("log")
        ax2.set_title(f"{ds}: W2 (mean of {len(seeds)} seeds)", fontsize=8.5)
        ax2.set_xlabel("iteration")
        for ax in (ax1, ax2):
            _grid(ax)
        if k == 0:
            ax1.legend(fontsize=7)
    fig.suptitle(f"Experiment B. Row 1: curl of the drift field ({ds_map}, seed {seeds[0]}), arrows = direction "
                 "of V, green = generated batch. Row 2: curl/div ratio, mean ± sd over seeds. "
                 "Row 3: late probe trajectories. Rows 4-5: convergence.", fontsize=9.5, color=INK, y=0.995)
    fig.savefig(out / "exp_b_curl_and_damping.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # variants that diverged (NaN fit) or failed to learn (late W2 > 1) on any dataset would set the axis scale
    failed = [n for n in names_f if any(not np.isfinite(np.mean(_vals(res, n, ds, "w2_late"))) or
                                        np.mean(_vals(res, n, ds, "w2_late")) > 1.0 for ds in datasets)]
    shown = [n for n in names_f if n not in failed]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True)
    forest(axes[0], res, shown, datasets, "path_smooth", "Δ smoothed late path, % of base (paired, 95% CI)",
           relative=True)
    forest(axes[1], res, shown, datasets, "w2_late", "Δ W2 (late) vs base (paired, 95% CI)")
    forest(axes[2], res, shown, datasets, "mmd2_late", "Δ MMD² (late) vs base (paired, 95% CI)")
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    half = (len(failed) + 1) // 2
    fig.suptitle("Experiment B: effect of each variant relative to the base run of the same seed (left of 0 = "
                 "shorter late paths / better fit).\nNot shown (diverged, or late W2 > 1 on some dataset; see "
                 f"exp_b_summary.md): {', '.join(failed[:half])},\n{', '.join(failed[half:])}. "
                 "base-emaeval paths are of EMA weights, so not comparable to the others.", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "exp_b_effects.png", dpi=140)
    plt.close(fig)
    return res


def cmd_report(a):
    out = Path("results")
    out.mkdir(exist_ok=True)
    if a.which in ("a", "all"):
        report_a(a.seeds, a.datasets, a.iters, out)
        print("wrote results/exp_a_summary.md, results/exp_a_transport.png")
    if a.which in ("b", "all"):
        report_b(a.seeds, a.datasets, a.iters, out)
        print("wrote results/exp_b_summary.md, results/exp_b_curl_and_damping.png, results/exp_b_effects.png")


# ----------------------------------------------------------------- CLI
def add_common(s, seeds=(0, 1, 2, 3, 4)):
    s.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS + CHIRAL_SETS)
    s.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
    s.add_argument("--iters", type=int, default=2000)
    s.add_argument("--workers", type=int, default=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="exp", required=True)
    s = sub.add_parser("baseline", help="proposal.md section 0 (multi-temperature)")
    add_common(s)
    s.set_defaults(func=cmd_baseline)
    s = sub.add_parser("sweep", help="run (or resume) the cached runs of Experiment A, B or both")
    s.add_argument("which", choices=("a", "b", "all", "blong", "skew"))
    s.add_argument("--device", default="cpu")
    s.add_argument("--only", nargs="+", help="run only these variant names")
    add_common(s)
    s.set_defaults(func=cmd_sweep)
    s = sub.add_parser("report", help="tables and figures from the cached runs")
    s.add_argument("which", choices=("a", "b", "all"))
    add_common(s)
    s.set_defaults(func=cmd_report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
