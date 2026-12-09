#!/usr/bin/env python
"""Extensions beyond the 2D toy benchmark (see docs/RESULTS.md).

1. gaussian-ot: Gaussian targets N(m, S) in d = 2, 8, 32. The OT map from N(0, I) is known in closed
   form, T*(eps) = m + S^(1/2) eps, so Experiment A's claim ("lambda makes f closer to the OT map")
   is checked against ground truth instead of a proxy.
2. mnist: drifting generators in the 16-d latent space of an MNIST autoencoder, scored by a separately
   trained classifier (Frechet distance in its features, class balance) and in latent space.

    python experiments/extensions.py gaussian-ot --workers 9
    python experiments/extensions.py mnist-prep    # autoencoder + classifier (in results/extensions/mnist/)
    python experiments/extensions.py mnist --workers 9 --variants base lam1e-02 ...

The drift is drifting_experiments.compute_V (any dimension). choice: temperatures are set relative to
the data's median pairwise distance, matching the 2D runs (tau / median distance = 0.05/2.6 ~ 0.02).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from drifting_experiments import compute_V, mmd2, path_metrics, paired, w2sq_assign

REL_TAUS = (0.02, 0.04, 0.08)          # tau / median pairwise data distance
OUT = Path("results/extensions")


def mlp(d: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))


def median_dist(y: torch.Tensor) -> float:
    d = torch.cdist(y[:1000], y[:1000])
    return float(d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median())


@dataclass(frozen=True)
class Run:
    task: str                     # "gauss8", "mnist" ...
    name: str = "base"
    seed: int = 0
    iters: int = 2000
    hidden: int = 256
    lr: float = 1e-3
    n: int = 256
    lam: float = 0.0
    lam_anneal: bool = False
    integrator: str = "euler"
    eta: float = 1.0
    ema_beta: float = 0.0
    ema_sign: int = -1
    ema_match: bool = False
    eval_ema: bool = False        # control: train as usual, evaluate EMA weights (decay 0.99)
    lam_match: float = 0.0        # kappa: scale-free transport penalty (see drifting_experiments.Config)
    lam_stop: float = 0.0         # lambda = 0 for this final fraction of training
    eval_every: int = 250


# ----------------------------------------------------------------- tasks
class GaussTask:
    """N(0, I_d) -> N(m, S); S has eigenvalues log-uniform in [0.3^2, 2^2], random eigenbasis, |m| = 2."""

    def __init__(self, d: int):
        g = torch.Generator().manual_seed(1000 + d)
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
        s = torch.exp(torch.empty(d, dtype=torch.float64).uniform_(math.log(0.3), math.log(2.0), generator=g))
        self.d, self.root = d, (q * s) @ q.T                  # S^(1/2), symmetric
        m = torch.randn(d, generator=g, dtype=torch.float64)
        self.m = 2 * m / m.norm()
        ge = torch.Generator().manual_seed(77)
        self.eps_eval = torch.randn(2000, d, generator=ge)
        self.real_eval = self.sample(2000, ge)
        self.taus = tuple(t * median_dist(self.real_eval) for t in REL_TAUS)

    def T(self, eps):
        return (self.m + eps.double() @ self.root).float()

    def sample(self, n, g):
        return self.T(torch.randn(n, self.d, generator=g))

    def evaluate(self, f, full=False):
        eps = self.eps_eval
        with torch.no_grad():
            x = f(eps)
        t = self.T(eps)
        out = {"w2": math.sqrt(w2sq_assign(x, self.real_eval)[0]),
               "map_err": float(((x - t) ** 2).sum(-1).mean() / ((t - eps) ** 2).sum(-1).mean()),
               "transport": float(((x - eps) ** 2).sum(-1).mean()),
               "ot_cost": float(((t - eps) ** 2).sum(-1).mean())}
        if full:
            out["ot_gap_rel"] = 1 - w2sq_assign(eps, x)[0] / out["transport"]
            mu, C = x.double().mean(0), torch.cov(x.double().T)
            S = self.root @ self.root
            out["bures_w2"] = float(math.sqrt(max(0.0, float(((mu - self.m) ** 2).sum() + _bures(C, S)))))
        return out


def _psd_sqrt(A):
    w, v = torch.linalg.eigh(A)
    return (v * w.clamp(min=0).sqrt()) @ v.T


def _bures(A, B):
    rA = _psd_sqrt(A)
    return float(torch.trace(A + B - 2 * _psd_sqrt(rA @ B @ rA)))


IMAGE_SETS = {"mnist": "MNIST", "fmnist": "FashionMNIST"}     # task name -> torchvision dataset


class MnistTask:
    """16-d standardized autoencoder latents of MNIST or Fashion-MNIST (from mnist-prep)."""

    def __init__(self, name: str = "mnist"):
        self.name = name
        z = torch.load(OUT / name / "latents.pt")
        self.train_z, self.test_z = z["train"], z["test"]
        self.d = self.train_z.shape[1]
        ge = torch.Generator().manual_seed(77)
        self.eps_eval = torch.randn(2000, self.d, generator=ge)
        self.real_eval = self.test_z[torch.randperm(len(self.test_z), generator=ge)[:2000]]
        self.taus = tuple(t * median_dist(self.real_eval) for t in REL_TAUS)
        self.med = median_dist(self.real_eval)
        self.ae, self.clf = load_models(name)
        st = torch.load(OUT / name / "test_feats.pt")
        self.mu_real, self.cov_real, self.p_real = st["mu"], st["cov"], st["p"]
        gi = torch.Generator().manual_seed(78)
        self.interp = torch.randn(2, 100, self.d, generator=gi)
        self.eps_fd = torch.randn(5000, self.d, generator=gi)

    def sample(self, n, g):
        return self.train_z[torch.randint(0, len(self.train_z), (n,), generator=g)]

    def decode(self, z):
        return self.ae.decode(z * self.ae.z_std + self.ae.z_mean)

    def evaluate(self, f, full=False):
        eps = self.eps_eval
        with torch.no_grad():
            x = f(eps)
        out = {"w2": math.sqrt(w2sq_assign(x, self.real_eval)[0]),
               "mmd2": mmd2(x, self.real_eval, sigmas=(0.5 * self.med, self.med, 2 * self.med)),
               "transport": float(((x - eps) ** 2).sum(-1).mean())}
        with torch.no_grad():
            feats, probs = [], []
            for chunk in self.eps_fd.split(1000):
                h, p = self.clf.features(self.decode(f(chunk)))
                feats.append(h)
                probs.append(p)
            h, p = torch.cat(feats).double(), torch.cat(probs).double()
        out["fd"] = frechet(h.mean(0), torch.cov(h.T), self.mu_real, self.cov_real)
        pc = p.mean(0)
        out["class_kl"] = float((pc * (pc / self.p_real).log()).sum())
        out["confidence"] = float(p.max(1).values.mean())
        if full:
            out["ot_gap_rel"] = 1 - w2sq_assign(eps, x)[0] / out["transport"]
            J = torch.func.vmap(torch.func.jacrev(f))(eps[:500]).detach()
            out["jac_frob2"] = float((J ** 2).sum((1, 2)).mean())
            out["map_asym"] = float(((J - J.transpose(1, 2)) ** 2).sum((1, 2)).mean() / (J ** 2).sum((1, 2)).mean())
            out.update(interp_metrics(self, f))
        return out


def frechet(mu1, c1, mu2, c2) -> float:
    return float(((mu1 - mu2) ** 2).sum() + _bures(c1, c2))


def interp_metrics(task, f, steps=16) -> dict:
    """Linear noise interpolations between 100 fixed pairs: decoded pixel path length relative to the
    straight pixel distance of the endpoints (1 = no detour), and class changes along the path."""
    a, b = task.interp
    t = torch.linspace(0, 1, steps)[:, None, None]
    with torch.no_grad():
        imgs = task.decode(f((1 - t) * a + t * b).reshape(-1, task.d)).reshape(steps, 100, -1)
        _, p = task.clf.features(imgs.reshape(-1, 1, 28, 28))
    seg = (imgs[1:] - imgs[:-1]).norm(dim=-1).sum(0)
    direct = (imgs[-1] - imgs[0]).norm(dim=-1)
    cls = p.argmax(1).reshape(steps, 100)
    return {"interp_detour": float((seg / direct.clamp(min=1e-6)).median()),
            "interp_class_changes": float((cls[1:] != cls[:-1]).float().sum(0).mean())}


def make_task(name: str):
    return GaussTask(int(name[5:])) if name.startswith("gauss") else MnistTask(name)


# ----------------------------------------------------------------- training
def train(cfg: Run, task) -> tuple[dict, dict]:
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    f = mlp(task.d, cfg.hidden)
    f_ema = copy.deepcopy(f).requires_grad_(False) if (cfg.ema_beta or cfg.eval_ema) else None
    fe = f_ema if cfg.eval_ema else f
    opt = torch.optim.AdamW(f.parameters(), lr=cfg.lr)
    gp = torch.Generator().manual_seed(5)
    probes = torch.randn(20, task.d, generator=gp)
    hist = {"v2": [], "eval": [{"iter": 0, **task.evaluate(fe)}]}
    with torch.no_grad():
        traj = [fe(probes)]
    for it in range(1, cfg.iters + 1):
        eps = torch.randn(cfg.n, task.d, generator=g)
        y = task.sample(cfg.n, g)
        x = f(eps)
        xd = x.detach()
        with torch.no_grad():
            V = compute_V(xd, y, xd, task.taus)
            if cfg.integrator == "heun":
                D = 0.5 * cfg.eta * (V + compute_V(xd + cfg.eta * V, y, xd, task.taus))
            else:
                D = cfg.eta * V
            if cfg.ema_beta:
                E = cfg.ema_sign * (xd - f_ema(eps))
                if cfg.ema_match:
                    e_rms = float(E.pow(2).sum(-1).mean().sqrt())
                    E = E * (float(D.pow(2).sum(-1).mean().sqrt()) / e_rms) if e_rms > 1e-12 else E * 0
                D = (1 - cfg.ema_beta) * D + cfg.ema_beta * E
            if cfg.lam_match:
                T = xd - eps
                t_rms = float(T.pow(2).sum(-1).mean().sqrt())
                D = D - (cfg.lam_match * float(D.pow(2).sum(-1).mean().sqrt()) / t_rms if t_rms else 0.0) * T
        lam = cfg.lam * (min(1.0, (cfg.iters - it) / (0.2 * cfg.iters)) if cfg.lam_anneal else 1.0)
        if cfg.lam_stop and it > (1 - cfg.lam_stop) * cfg.iters:
            lam = 0.0
        loss = ((x - (xd + D)) ** 2).sum(-1).mean()
        if lam:
            loss = loss + lam * ((x - eps) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            if f_ema is not None:
                for pe, p in zip(f_ema.parameters(), f.parameters()):
                    pe.lerp_(p, 0.01)
            traj.append(fe(probes))
        hist["v2"].append(float((V ** 2).sum(-1).mean()))
        if it % cfg.eval_every == 0 or it == cfg.iters:
            hist["eval"].append({"iter": it, **task.evaluate(fe, full=(it == cfg.iters))})
    final = dict(hist["eval"][-1])
    traj = torch.stack(traj).numpy()
    final.update(path_metrics(traj, cfg.iters // 2))
    # the first sweep smoothed only the first 2 coordinates (a bug); keep that projection for comparisons
    final["path_smooth_2d"] = path_metrics(traj[..., :2], cfg.iters // 2)["path_smooth"]
    late = [e for e in hist["eval"] if e["iter"] >= 0.8 * cfg.iters]
    for k in ("w2", "mmd2", "fd", "class_kl", "map_err"):
        if k in final:
            final[f"{k}_late"] = float(np.mean([e[k] for e in late]))
    return {"config": asdict(cfg), "final": final, "history": hist}, {"state": fe.state_dict()}


def _path(cfg: Run) -> Path:
    return OUT / "runs" / f"{cfg.task}__{cfg.name}__s{cfg.seed}.json"


def _job(cfg: Run) -> str:
    torch.set_num_threads(1)
    p = _path(cfg)
    if p.exists():
        return f"cached {p.name}"
    t0 = time.time()
    res, extra = train(cfg, make_task(cfg.task))
    res["seconds"] = time.time() - t0
    torch.save(extra["state"], p.with_suffix(".pt"))
    p.write_text(json.dumps(res))
    fin = res["final"]
    keys = [k for k in ("w2_late", "map_err_late", "fd_late", "ot_gap_rel", "path_smooth") if k in fin]
    return f"{p.stem:40s} " + "  ".join(f"{k} {fin[k]:.3f}" for k in keys) + f"  {res['seconds']:.0f}s"


def run_all(cfgs, workers):
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    todo = [c for c in cfgs if not _path(c).exists()]
    print(f"{len(cfgs)} runs, {len(todo)} to do on {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(_job, c) for c in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(todo)}] {fut.result()}", flush=True)


def load(cfg: Run) -> dict:
    res = json.loads(_path(cfg).read_text())
    if "path_smooth_2d" not in res["final"]:   # first sweep: its path_smooth was the 2-coordinate projection
        res["final"]["path_smooth_2d"] = res["final"]["path_smooth"]
    return res


def table(cfgs_by_variant: dict, tasks, seeds, metrics) -> str:
    """Mean ± sd over seeds, with the paired difference to 'base' and its 95% CI (* = excludes 0)."""
    lines = ["| task | variant | " + " | ".join(m[1] for m in metrics) + " |", "|" + "---|" * (2 + len(metrics))]
    for task in tasks:
        base = [load(Run(task=task, seed=s, **cfgs_by_variant["base"])) for s in seeds]
        for name, kw in cfgs_by_variant.items():
            rs = [load(Run(task=task, seed=s, **kw)) for s in seeds]
            cells = []
            for key, _, spec in metrics:
                v = [r["final"][key] for r in rs]
                cell = f"{np.mean(v):{spec}} ± {np.std(v):{spec}}"
                if name != "base":
                    dm, hw = paired(v, [r["final"][key] for r in base])
                    cell += f" (Δ {dm:+{spec}}{'*' if abs(dm) > hw else ''})"
                cells.append(cell)
            lines.append(f"| {task} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------- MNIST models
class AE(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(64 * 7 * 7, d))
        self.dec = nn.Sequential(nn.Linear(d, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())
        self.register_buffer("z_mean", torch.zeros(d))
        self.register_buffer("z_std", torch.ones(d))

    def decode(self, z):
        return self.dec(z)


class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Flatten(), nn.Linear(9216, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.body(x))

    def features(self, x):
        h = self.body(x.reshape(-1, 1, 28, 28))
        return h, self.head(h).softmax(1)


def load_models(name: str = "mnist"):
    ae, clf = AE(), Clf()
    ae.load_state_dict(torch.load(OUT / name / "ae.pt"))
    clf.load_state_dict(torch.load(OUT / name / "clf.pt"))
    return ae.eval().requires_grad_(False), clf.eval().requires_grad_(False)


def cmd_mnist_prep(a):
    from torchvision import datasets
    d = OUT / a.dataset
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls = getattr(datasets, IMAGE_SETS[a.dataset])
    tr = cls("data", train=True, download=True)
    te = cls("data", train=False, download=True)
    xtr, ytr = tr.data.float().div(255).unsqueeze(1).to(dev), tr.targets.to(dev)
    xte, yte = te.data.float().div(255).unsqueeze(1).to(dev), te.targets.to(dev)
    ae, clf = AE().to(dev), Clf().to(dev)
    for model, name, epochs in ((ae, "ae", 8), (clf, "clf", 3)):
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for ep in range(epochs):
            perm = torch.randperm(len(xtr), device=dev)
            tot = 0.0
            for idx in perm.split(128):
                xb = xtr[idx]
                if name == "ae":   # choice: small latent noise keeps the decoder smooth between codes
                    z = model.enc(xb)
                    loss = F.binary_cross_entropy(model.dec(z + 0.05 * z.detach().std() * torch.randn_like(z)), xb)
                else:
                    loss = F.cross_entropy(model(xb), ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            print(f"{name} epoch {ep + 1}: loss {tot / len(xtr):.4f}", flush=True)
    clf.eval()
    with torch.no_grad():
        acc = (torch.cat([clf(c).argmax(1) for c in xte.split(1000)]) == yte).float().mean()
        ae.eval()
        ztr = torch.cat([ae.enc(c) for c in xtr.split(1000)])
        zte = torch.cat([ae.enc(c) for c in xte.split(1000)])
        ae.z_mean.copy_(ztr.mean(0))
        ae.z_std.copy_(ztr.std(0))
        rec = torch.cat([ae.dec(ae.enc(c)) for c in xte.split(1000)])
        acc_rec = (torch.cat([clf(c).argmax(1) for c in rec.split(1000)]) == yte).float().mean()
        feats, probs = zip(*[clf.features(c) for c in xte.split(1000)])
        h = torch.cat(feats).double()
        feats_rec = torch.cat([clf.features(c)[0] for c in rec.split(1000)]).double()
    print(f"classifier test accuracy {acc:.4f}; on AE reconstructions {acc_rec:.4f}")
    ae, clf, ztr, zte, h, feats_rec, yte = (t.cpu() for t in (ae, clf, ztr, zte, h, feats_rec, yte))
    torch.save(ae.state_dict(), d / "ae.pt")
    torch.save(clf.state_dict(), d / "clf.pt")
    torch.save({"train": (ztr - ae.z_mean) / ae.z_std, "test": (zte - ae.z_mean) / ae.z_std}, d / "latents.pt")
    p = torch.bincount(yte, minlength=10).double() / len(yte)
    torch.save({"mu": h.mean(0), "cov": torch.cov(h.T), "p": p}, d / "test_feats.pt")
    fd_rec = frechet(feats_rec.mean(0), torch.cov(feats_rec.T), h.mean(0), torch.cov(h.T))
    # floor: two halves of the test set
    fd_half = frechet(h[:5000].mean(0), torch.cov(h[:5000].T), h[5000:].mean(0), torch.cov(h[5000:].T))
    info = {"clf_acc": float(acc), "clf_acc_on_recon": float(acc_rec), "fd_recon_vs_test": fd_rec,
            "fd_test_half_vs_half": fd_half}
    (d / "prep.json").write_text(json.dumps(info, indent=1))
    print(info)


# ----------------------------------------------------------------- commands
GAUSS_VARIANTS = {"base": {}, "lam1e-03": {"lam": 1e-3}, "lam1e-02": {"lam": 1e-2}, "lam1e-01": {"lam": 1e-1},
                  # remedy for the fit cost seen at d = 2 (added after the first Gaussian sweep)
                  "lam1e-02-anneal": {"lam": 1e-2, "lam_anneal": True},
                  "lam1e-01-anneal": {"lam": 1e-1, "lam_anneal": True},
                  # scale-free penalty (added after the fit cost was found to depend on the transport scale)
                  **{f"kappa{k:g}": {"lam_match": k} for k in (0.1, 0.3, 1.0)},
                  **{f"lam{l:.0e}-stop50": {"lam": l, "lam_stop": 0.5} for l in (1e-2, 1e-1)}}


def cmd_gaussian(a):
    tasks = [f"gauss{d}" for d in a.dims]
    cfgs = [Run(task=t, name=n, seed=s, iters=a.iters, **kw)
            for t in tasks for n, kw in GAUSS_VARIANTS.items() for s in a.seeds]
    run_all(cfgs, a.workers)
    variants = {n: {"name": n, "iters": a.iters, **kw} for n, kw in GAUSS_VARIANTS.items()}
    metrics = [("w2_late", "W2 (late)", ".3f"), ("map_err_late", "‖f − T*‖² / ‖T* − id‖²", ".3f"),
               ("ot_gap_rel", "OT gap / transport", ".3f"), ("bures_w2", "Bures W2", ".3f")]
    floors = []
    for t in tasks:
        task = make_task(t)
        other = task.sample(2000, torch.Generator().manual_seed(99))
        floors.append(f"| {t} | {math.sqrt(w2sq_assign(task.real_eval, other)[0]):.3f} | "
                      f"{float(((task.T(task.eps_eval) - task.eps_eval) ** 2).sum(-1).mean()):.2f} |")
    txt = ("# Gaussian targets: distance to the true OT map\n\n"
           "`‖f − T*‖² / ‖T* − id‖²`: mean squared distance of the learned map from the closed-form OT map "
           "T*(ε) = m + S^½ε, relative to T*'s own transport cost (0 = the OT map; 1 = as far from T* as T* is "
           "from the identity). Late = mean over the last 20% of evaluations.\n\n" +
           table(variants, tasks, a.seeds, metrics) +
           "\n\n| task | W2 floor (real vs real, 2,000 each) | OT cost E‖T*(ε) − ε‖² |\n|---|---|---|\n" +
           "\n".join(floors) + "\n")
    (OUT / "gaussian_ot.md").write_text(txt)
    print(txt)


MNIST_VARIANTS = {
    "base": {},
    **{f"lam{l:.0e}": {"lam": l} for l in (1e-3, 1e-2, 1e-1)},
    **{f"lam{l:.0e}-anneal": {"lam": l, "lam_anneal": True} for l in (1e-3, 1e-2, 1e-1)},
    **{f"kappa{k:g}": {"lam_match": k} for k in (0.1, 0.3, 1.0)},
    **{f"lam{l:.0e}-stop50": {"lam": l, "lam_stop": 0.5} for l in (1e-2, 1e-1)},
    "heun-eta1": {"integrator": "heun", "eta": 1.0},
    "base-emaeval": {"eval_ema": True},
    **{f"ema-{sd}-m-b{b:g}": {"ema_beta": b, "ema_sign": sg, "ema_match": True}
       for sd, sg in (("push", 1), ("pull", -1)) for b in (0.1, 0.3, 0.5)},
}


def cmd_mnist(a):
    ds = a.dataset
    variants = {n: MNIST_VARIANTS[n] for n in ["base"] + [v for v in a.variants if v != "base"]}
    cfgs = [Run(task=ds, name=n, seed=s, iters=a.iters, hidden=512, eval_every=500, **kw)
            for n, kw in variants.items() for s in a.seeds]
    run_all(cfgs, a.workers)
    prep = json.loads((OUT / ds / "prep.json").read_text())
    task = MnistTask(ds)
    other = task.test_z[torch.randperm(len(task.test_z), generator=torch.Generator().manual_seed(99))[:2000]]
    w2_floor = math.sqrt(w2sq_assign(task.real_eval, other)[0])
    from torchvision import datasets            # FD floors at the same sample size (5,000) as the generators
    xtr = getattr(datasets, IMAGE_SETS[ds])("data", train=True, download=True).data.float().div(255).unsqueeze(1)
    idx = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(98))[:5000]
    with torch.no_grad():
        h_real = task.clf.features(xtr[idx])[0].double()
        h_rec = task.clf.features(task.ae.dec(task.ae.enc(xtr[idx])))[0].double()
    prep["fd_train5k_vs_test"] = frechet(h_real.mean(0), torch.cov(h_real.T), task.mu_real, task.cov_real)
    prep["fd_recon_train5k_vs_test"] = frechet(h_rec.mean(0), torch.cov(h_rec.T), task.mu_real, task.cov_real)
    metrics = [("fd_late", "FD, classifier features", ".2f"), ("class_kl_late", "class KL", ".4f"),
               ("w2_late", "latent W2", ".3f"), ("mmd2_late", "latent MMD²", ".1e"),
               ("ot_gap_rel", "OT gap / transport", ".3f"), ("transport", "transport", ".1f"),
               ("jac_frob2", "E‖J‖²_F", ".1f"), ("interp_detour", "interp. detour", ".3f"),
               ("interp_class_changes", "class changes / interp.", ".2f"),
               ("path_smooth_2d", "late path, smoothed (first 2 latent coords)", ".3f")]
    vk = {n: {"name": n, "iters": a.iters, "hidden": 512, "eval_every": 500, **kw} for n, kw in variants.items()}
    txt = (f"# {IMAGE_SETS[ds]}, 16-d autoencoder latent ({len(a.seeds)} seeds, paired, {a.iters} iterations)\n\n"
           f"References: classifier test accuracy {prep['clf_acc']:.4f} ({prep['clf_acc_on_recon']:.4f} on AE "
           f"reconstructions). FD floors at 5,000 samples vs the test set: real training images "
           f"{prep['fd_train5k_vs_test']:.2f}; their AE reconstructions {prep['fd_recon_train5k_vs_test']:.2f} "
           f"(the best this decoder allows). Latent W2 floor (test vs test, 2,000 each) {w2_floor:.3f}.\n\n"
           "FD: Fréchet distance between 5,000 decoded samples and the 10,000 test images in the classifier's "
           "128-d features. Class KL: KL(generated class mix ‖ test class mix). Interp. detour: decoded pixel path "
           "length of a 16-step noise interpolation over the straight pixel distance of its endpoints (median "
           "over 100 pairs).\n\n" + table(vk, [ds], a.seeds, metrics) + "\n")
    (OUT / f"{ds}.md").write_text(txt)
    print(txt)
    plot_mnist_samples(task, a.iters)


def _gen(task, name, seed, hidden):
    f = mlp(task.d, hidden)
    f.load_state_dict(torch.load(_path(Run(task=task_name(task), name=name, seed=seed)).with_suffix(".pt")))
    return f.eval()


def task_name(task) -> str:
    return task.name if isinstance(task, MnistTask) else f"gauss{task.d}"


def plot_mnist_samples(task, iters, panels=(("base", 0), ("base", 1), ("lam1e-02", 0), ("lam1e-02", 1),
                                             ("lam1e-01", 0), ("heun-eta1", 0), ("ema-pull-m-b0.1", 0),
                                             ("base-emaeval", 0))):
    from drifting_experiments import _plt
    plt = _plt()
    panels = [p for p in panels if _path(Run(task=task.name, name=p[0], seed=p[1])).exists()]
    rows = math.ceil(len(panels) / 4)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.6 * rows), squeeze=False)
    eps = torch.randn(36, task.d, generator=torch.Generator().manual_seed(3))
    for ax, (name, seed) in zip(axes.flat, panels):
        with torch.no_grad():
            img = task.decode(_gen(task, name, seed, 512)(eps)).reshape(6, 6, 28, 28).permute(0, 2, 1, 3)
        ax.imshow(img.reshape(6 * 28, 6 * 28).numpy(), cmap="gray_r", vmin=0, vmax=1)
        fd = load(Run(task=task.name, name=name, seed=seed))["final"]["fd_late"]
        ax.set_title(f"{name}, seed {seed}  (FD {fd:.1f})", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"{IMAGE_SETS[task.name]} latent drifting: the same 36 noise vectors in every panel.\nTop row: "
                 "two seeds of the baseline map the same noise to different images; two seeds with λ = 0.01 map it "
                 "to nearly the same images (the OT map is unique).", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / f"{task.name}_samples.png", dpi=130)
    plt.close(fig)


def cmd_agreement(a):
    """Cross-seed agreement of the learned maps (exploratory, added after the sweeps)."""
    from drifting_experiments import map_disagreement
    lines = ["# Cross-seed map agreement\n",
             "Map disagreement: E‖f_s(ε) − f_s'(ε)‖² / the same with one side shuffled (0 = same map, 1 = unrelated), "
             "mean over seed pairs. MNIST class agreement: share of 2,000 noise vectors that two seeds decode to the "
             "same class (chance = Σ p_c² ≈ 0.10).\n",
             "| task | variant | map disagreement | class agreement |", "|---|---|---|---|"]
    for tname, variants, hidden in ([(n, list(MNIST_VARIANTS), 512) for n in IMAGE_SETS
                                     if (OUT / n / "latents.pt").exists()] +
                                    [(f"gauss{d}", list(GAUSS_VARIANTS), 256) for d in (2, 8, 32)]):
        task = make_task(tname)
        eps = task.eps_eval
        for name in variants:
            seeds = [s for s in (0, 1, 2) if _path(Run(task=tname, name=name, seed=s)).exists()]
            if len(seeds) < 2:
                continue
            with torch.no_grad():
                outs = [_gen(task, name, s, hidden)(eps) for s in seeds]
            pairs = [(i, j) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
            dis = [map_disagreement(outs[i].numpy(), outs[j].numpy()) for i, j in pairs]
            cls = ""
            if tname in IMAGE_SETS and all(torch.isfinite(o).all() and o.abs().max() < 1e3 for o in outs):
                with torch.no_grad():
                    lab = [task.clf.features(task.decode(o))[1].argmax(1) for o in outs]
                cls = f"{np.mean([(lab[i] == lab[j]).float().mean().item() for i, j in pairs]):.3f}"
            lines.append(f"| {tname} | {name} | {np.mean(dis):.3f} ± {np.std(dis):.3f} | {cls} |")
    (OUT / "agreement.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gaussian-ot")
    s.add_argument("--dims", nargs="+", type=int, default=[2, 8, 32])
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--iters", type=int, default=3000)
    s.add_argument("--workers", type=int, default=9)
    s.set_defaults(func=cmd_gaussian)
    s = sub.add_parser("mnist-prep")
    s.add_argument("--dataset", default="mnist", choices=list(IMAGE_SETS))
    s.set_defaults(func=cmd_mnist_prep)
    s = sub.add_parser("mnist")
    s.add_argument("--dataset", default="mnist", choices=list(IMAGE_SETS))
    s.add_argument("--variants", nargs="+", default=["base"], choices=list(MNIST_VARIANTS))
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--iters", type=int, default=4000)
    s.add_argument("--workers", type=int, default=9)
    s.set_defaults(func=cmd_mnist)
    s = sub.add_parser("agreement")
    s.set_defaults(func=cmd_agreement)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
