#!/usr/bin/env python
"""Experiment C (exploratory, docs/PLAN.md amendments 9-11): when does the drift's curl make samples circulate?

Experiment B found curl in the double-softmax field but no orbiting. The part of V that is not a gradient
moves samples only along directions that keep the generated density fixed (it stirs the map), and it
vanishes with V when the generator fits. So circulation needs a residual V that never vanishes, a
direction to push along, and chiral data (mirror-symmetric data cancels the push). Four parts:

  C1 field     push of V along the rotation of an isotropic Gaussian q, per dataset and normalization
  C2 affine    x = A eps + b; rotating eps leaves q unchanged. Does the map rotate? Does an EMA of the
               weights shrink the samples? Does the transport penalty lock the rotation?
  C3 template  x = R_phi T, T a fixed k-arm template, data a 5-arm pinwheel: does phi lock or keep turning?
  C4 skew      the 2D MLP of Experiments A and B on chiral sets and their mirror images: is the map's
               leftover tilt at lambda = 0.01 signed by the data's handedness? Does a curl-free field of the
               same size remove it?

Run from the repository root:

    python experiments/curl_toys.py sweep --workers 32   # C1-C4, cached in results/curl/runs/ and results/runs/
    python experiments/curl_toys.py report               # results/curl/summary.md and results/curl/curl_toys.png
    python experiments/curl_toys.py mitigate --workers 32  # C5: fixes for the shrinking EMA, with its report
    python experiments/curl_toys.py latent --workers 12  # C6: 16-d MNIST latents, runs + results/curl/latent.{md,png}
    python experiments/curl_toys.py viz                  # results/curl/viz.json for the explainer page
    python experiments/curl_toys.py viz-c5               # adds the C5 curves to it
    python experiments/curl_toys.py sweep --smoke        # tiny versions into results/curl_smoke/ (code check)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

import drifting_experiments as de
from drifting_experiments import compute_V, mmd2, paired, sample_data, w2

R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
SEEDS = (0, 1, 2, 3, 4)
DECAYS = (0.99, 0.999, 0.9999)
FIELD_SETS = ("pinwheel", "pinwheel-mirror", "swissroll", "swissroll-mirror", "ring", "bimodal")
FIELD_NORMS = ("double", "row", "none")
SKEW_SETS = ("swissroll", "swissroll-mirror", "pinwheel", "pinwheel-mirror")


def out_dir(smoke: bool) -> Path:
    return Path("results/curl_smoke" if smoke else "results/curl")


def iters_of(full: int, smoke: bool, tiny: int) -> int:
    return tiny if smoke else full


# ----------------------------------------------------------------- C1: field level
def torque_job(ds: str, norm: str, batches: int) -> dict:
    """Push of V along the rotation of an isotropic Gaussian matched to the data's mean and second moment,
    as a correlation: E[V.u] / (RMS|V| RMS|u|), u = R90 (x - mean). Exactly 0 for a gradient field."""
    g = torch.Generator().manual_seed(7)
    y_all = sample_data(ds, 20000, g)
    m = y_all.mean(0)
    c = float(((y_all - m) ** 2).sum(1).mean().div(2).sqrt())
    rel = []
    for _ in range(batches):
        x = m + c * torch.randn(256, 2, generator=g)
        V = compute_V(x, sample_data(ds, 256, g), x, norm=norm)
        u = (x - m) @ R90.T
        rel.append(float((V * u).sum(1).mean() / (V.pow(2).sum(1).mean().sqrt() * u.pow(2).sum(1).mean().sqrt())))
    return {"ds": ds, "norm": norm, "rel": rel}


# ----------------------------------------------------------------- C2: affine generator
@dataclass(frozen=True)
class Affine:
    dataset: str
    norm: str = "double"
    seed: int = 0
    iters: int = 6000
    lam: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 0.01
    n: int = 256
    lam_anneal: bool = False        # C5: decay lam linearly to 0 over the last 20%
    lam_stop: float = 0.0           # C5: lam = 0 for this final fraction
    integrator: str = "euler"       # C5: "heun" as in Experiment B
    eta: float = 1.0
    pull_beta: float = 0.0          # C5: Experiment B's matched EMA-pull toward a decay-0.99 EMA

    def stem(self) -> str:
        extra = ("-anneal" if self.lam_anneal else "") + (f"-stop{self.lam_stop:g}" if self.lam_stop else "") + \
                (f"__{self.integrator}-eta{self.eta:g}" if (self.integrator, self.eta) != ("euler", 1.0) else "") + \
                (f"__pull{self.pull_beta:g}" if self.pull_beta else "")
        return f"affine__{self.dataset}__{self.norm}__lam{self.lam:g}{extra}__it{self.iters}__s{self.seed}"


def gauge_angle(A: torch.Tensor) -> float:
    """Angle of the rotation factor R in A = P R (P symmetric positive definite): the free direction,
    since x = A eps has the same distribution for every R."""
    U, _, Vh = torch.linalg.svd(A)
    R = U @ Vh
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def ema_spread_predicted(d: float, omega: float) -> float:
    """Spread of an EMA (decay d) of a map rotating steadily by omega per iteration, relative to the map."""
    return (1 - d) / abs(1 - d * complex(math.cos(omega), math.sin(omega)))


def late_slope(it, y, start_frac=0.5) -> float:
    it, y = np.asarray(it, float), np.asarray(y, float)
    k = it >= start_frac * it[-1]
    return float(np.polyfit(it[k], y[k], 1)[0])


def train_affine(cfg: Affine, snap_every: int = 0) -> dict:
    """snap_every > 0 also records A, b and their EMA (decay 0.9999) every snap_every iterations, for the
    visualization; training is the same either way."""
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    A = torch.nn.Parameter(torch.eye(2) + 0.1 * torch.randn(2, 2))
    b = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([A, b], lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = {d: (A.detach().clone(), b.detach().clone()) for d in DECAYS}
    pull = (A.detach().clone(), b.detach().clone()) if cfg.pull_beta else None    # decay 0.99, as in Experiment B
    every = max(1, cfg.iters // 600)
    rec = {"it": [], "phi": [], "sv": [], "ema_sv": {str(d): [] for d in DECAYS}}
    snaps = {"it": [], "A": [], "b": [], "A_ema": [], "b_ema": []}
    phi, prev = 0.0, gauge_angle(A.detach())
    for it in range(1, cfg.iters + 1):
        eps = torch.randn(cfg.n, 2, generator=g)
        y = sample_data(cfg.dataset, cfg.n, g)
        x = eps @ A.T + b
        with torch.no_grad():
            xd = x.detach()
            V = compute_V(xd, y, xd, norm=cfg.norm)
            if cfg.integrator == "heun":                 # Experiment B: V at the predicted point, same batch
                V = 0.5 * cfg.eta * (V + compute_V(xd + cfg.eta * V, y, xd, norm=cfg.norm))
            elif cfg.eta != 1.0:
                V = cfg.eta * V
            if cfg.pull_beta:                            # Experiment B's ema-pull, matched to the drift's RMS
                E = (eps @ pull[0].T + pull[1]) - xd
                e_rms = float(E.pow(2).sum(1).mean().sqrt())
                E = E * (float(V.pow(2).sum(1).mean().sqrt()) / e_rms) if e_rms > 1e-12 else E * 0
                V = (1 - cfg.pull_beta) * V + cfg.pull_beta * E
        loss = (x - (x.detach() + V)).pow(2).sum(1).mean()
        lam = cfg.lam * (min(1.0, (cfg.iters - it) / (0.2 * cfg.iters)) if cfg.lam_anneal else 1.0)
        if cfg.lam_stop and it > (1 - cfg.lam_stop) * cfg.iters:
            lam = 0.0
        if lam:
            loss = loss + lam * (x - eps).pow(2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for d, (Ae, be) in ema.items():
                Ae.lerp_(A, 1 - d)
                be.lerp_(b, 1 - d)
            if pull is not None:
                pull[0].lerp_(A, 0.01)
                pull[1].lerp_(b, 0.01)
            a = gauge_angle(A)
        phi += (a - prev + math.pi) % (2 * math.pi) - math.pi          # unwrap
        prev = a
        if snap_every and (it % snap_every == 0 or it == 1):
            Ae, be = ema[0.9999]
            for k, v in (("A", A), ("b", b), ("A_ema", Ae), ("b_ema", be)):
                snaps[k].append([round(float(t), 5) for t in v.detach().reshape(-1)])
            snaps["it"].append(it)
        if it % every == 0:
            rec["it"].append(it)
            rec["phi"].append(phi)
            rec["sv"].append(torch.linalg.svdvals(A.detach()).tolist())
            for d, (Ae, _) in ema.items():
                rec["ema_sv"][str(d)].append(torch.linalg.svdvals(Ae).tolist())
    rate = late_slope(rec["it"], rec["phi"])                          # rad per iteration
    it = np.asarray(rec["it"])
    late = it >= 0.8 * cfg.iters
    live = np.asarray(rec["sv"]).mean(1)
    final = {"rate_per_1k": 1000 * rate, "sv_live": float(live[late].mean())}
    ev = de.eval_set(cfg.dataset)
    with torch.no_grad():
        gens = {"live": ev["eps"] @ A.detach().T + b.detach()}
        gens.update({str(d): ev["eps"] @ Ae.T + be for d, (Ae, be) in ema.items()})
    for d in DECAYS:
        ratio = float((np.asarray(rec["ema_sv"][str(d)]).mean(1)[late] / live[late]).mean())
        burned_in = 0.8 * cfg.iters * (1 - d) >= 4                     # init weight in the EMA <= e^-4
        final[f"ema_ratio_{d}"] = ratio if burned_in else float("nan")
        final[f"ema_ratio_pred_{d}"] = ema_spread_predicted(d, abs(rate)) if burned_in else float("nan")
    for k, x in gens.items():
        final[f"mmd2_{k}"] = mmd2(x, ev["real"])
        final[f"w2_{k}"] = w2(x, ev["real"])
    out = {"config": asdict(cfg), "final": final, "record": rec}
    if snap_every:
        out["snaps"] = snaps
    return out


# ----------------------------------------------------------------- C3: rigid template
@dataclass(frozen=True)
class Template:
    kind: str                       # "same" (the data itself) or "armsK" (K straight arms)
    dataset: str = "pinwheel"
    norm: str = "double"
    seed: int = 0
    iters: int = 8000
    lr: float = 1e-3
    n: int = 256

    def stem(self) -> str:
        return f"template__{self.kind}__{self.dataset}__{self.norm}__it{self.iters}__s{self.seed}"


def template(kind: str, dataset: str, n: int, g: torch.Generator) -> torch.Tensor:
    """'same': the data distribution itself (well specified). 'armsK': K straight arms with the pinwheel's
    radial profile and width (achiral: each arm is mirror-symmetric about its own axis)."""
    if kind == "same":
        return sample_data(dataset, n, g)
    k = int(kind[4:])
    r = 1.0 + 0.3 * torch.randn(n, generator=g)
    ang = 2 * math.pi * torch.randint(0, k, (n,), generator=g) / k + 0.25 * math.e
    return 1.6 * torch.stack([r * ang.cos(), r * ang.sin()], 1) + 0.08 * torch.randn(n, 2, generator=g)


def period(kind: str) -> float:
    """phi -> phi + period maps the (template, pinwheel) pair onto itself."""
    return 2 * math.pi / (5 if kind == "same" else math.lcm(5, int(kind[4:])))


def rotate(x: torch.Tensor, phi) -> torch.Tensor:
    phi = torch.as_tensor(phi, dtype=x.dtype)
    c, s = torch.cos(phi), torch.sin(phi)
    return torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], 1)


def template_eval_sets(kind: str, dataset: str):
    ge = torch.Generator().manual_seed(de.EVAL_SEED)
    return template(kind, dataset, 2000, ge), sample_data(dataset, 2000, ge)


def train_template(cfg: Template) -> dict:
    g = torch.Generator().manual_seed(cfg.seed)
    P = period(cfg.kind)
    phi = torch.nn.Parameter(torch.tensor(P * (cfg.seed + 0.5) / len(SEEDS)))
    opt = torch.optim.AdamW([phi], lr=cfg.lr, weight_decay=0.0)
    ev_t, ev_y = template_eval_sets(cfg.kind, cfg.dataset)
    every, fit_every = max(1, cfg.iters // 800), max(10, cfg.iters // 80)
    rec = {"it": [], "phi": [], "fit_it": [], "mmd2": []}
    for it in range(1, cfg.iters + 1):
        x = rotate(template(cfg.kind, cfg.dataset, cfg.n, g), phi)
        with torch.no_grad():
            V = compute_V(x.detach(), sample_data(cfg.dataset, cfg.n, g), x.detach(), norm=cfg.norm)
        loss = (x - (x.detach() + V)).pow(2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        a = float(phi.detach())
        if it % every == 0:
            rec["it"].append(it)
            rec["phi"].append(a)
        if it > cfg.iters // 2 and it % fit_every == 0:
            rec["fit_it"].append(it)
            rec["mmd2"].append(mmd2(rotate(ev_t, a), ev_y))
    it, ph = np.asarray(rec["it"]), np.asarray(rec["phi"])
    half = ph[it >= cfg.iters // 2][0]
    final = {"travel_late": float((ph[-1] - half) / P), "rate_per_1k": 1000 * late_slope(it, ph),
             "mmd2_late_mean": float(np.mean(rec["mmd2"])), "mmd2_late_min": float(np.min(rec["mmd2"])),
             "mmd2_late_max": float(np.max(rec["mmd2"])), "period": P}
    return {"config": asdict(cfg), "final": final, "record": rec}


def scan_job(kind: str, dataset: str, norm: str, n_phi: int, batches: int) -> dict:
    """Force on phi over one period, as a correlation E[V.u] / (RMS|V| RMS|u|) with u = R90 x, and MMD^2
    against the fixed evaluation sets at each angle (for the best-angle fit)."""
    g = torch.Generator().manual_seed(11)
    P = period(kind)
    ev_t, ev_y = template_eval_sets(kind, dataset)
    out = {"kind": kind, "dataset": dataset, "norm": norm, "phi": [], "force": [], "force_se": [], "mmd2": []}
    for i in range(n_phi):
        a = P * i / n_phi
        f = []
        for _ in range(batches):
            x = rotate(template(kind, dataset, 256, g), a)
            V = compute_V(x, sample_data(dataset, 256, g), x, norm=norm)
            u = x @ R90.T
            f.append(float((V * u).sum(1).mean() / (V.pow(2).sum(1).mean().sqrt() * u.pow(2).sum(1).mean().sqrt())))
        out["phi"].append(a)
        out["force"].append(float(np.mean(f)))
        out["force_se"].append(float(np.std(f, ddof=1) / math.sqrt(len(f))) if len(f) > 1 else float("nan"))
        out["mmd2"].append(mmd2(rotate(ev_t, a), ev_y))
    return out


# ----------------------------------------------------------------- C4: 2D MLP (drifting_experiments)
def skew_configs(smoke: bool) -> list:
    extra = {"iters": 120, "eval_every": 60} if smoke else {"iters": 2000}
    cfgs = [de.Config(name=name, dataset=ds, seed=s, **kw, **extra)
            for name, kw in de.SKEW_VARIANTS for ds in SKEW_SETS for s in SEEDS]
    kw = dict(de.SKEW_VARIANTS)["skew-lam1e-02"]
    return cfgs + [de.Config(name="skew-lam1e-02", dataset="ring", seed=s, **kw, **extra) for s in SEEDS]


def set_mlp_runs(smoke: bool):
    if smoke:
        de.RUNS = out_dir(True) / "mlp_runs"
        de.RUNS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------- jobs
def affine_configs(smoke: bool) -> tuple[list, list]:
    short, long_ = iters_of(6000, smoke, 60), iters_of(60000, smoke, 300)
    main = [Affine(ds, norm, s, short) for ds in ("pinwheel", "pinwheel-mirror", "ring", "swissroll")
            for norm in ("double", "none") for s in SEEDS]
    main += [Affine("pinwheel", "double", s, short, lam) for lam in (1e-3, 1e-2) for s in SEEDS]
    longs = [Affine(ds, "double", s, long_) for ds in ("pinwheel", "ring") for s in SEEDS]
    return main, longs


def template_configs(smoke: bool) -> list:
    it = iters_of(8000, smoke, 80)
    cfgs = [Template(kind, "pinwheel", norm, s, it) for kind in ("same", "arms5", "arms6", "arms7")
            for norm in ("double", "none") for s in SEEDS]
    return cfgs + [Template("arms7", "pinwheel-mirror", norm, s, it) for norm in ("double", "none") for s in SEEDS]


SCANS = [(k, "pinwheel", n) for k in ("same", "arms5", "arms6", "arms7") for n in ("double", "none")] + \
        [("arms7", "pinwheel-mirror", n) for n in ("double", "none")]


def _save(path: Path, res: dict, t0: float) -> str:
    res["seconds"] = time.time() - t0
    path.write_text(json.dumps(res))
    return f"{path.stem:60s} {res['seconds']:.0f}s"


def run_job(kind: str, payload, smoke: bool) -> str:
    torch.set_num_threads(1)
    out, t0 = out_dir(smoke), time.time()
    if kind == "mlp":
        set_mlp_runs(smoke)
        return de._run_job(payload)
    if kind == "affine":
        p = out / "runs" / f"{payload.stem()}.json"
        return f"cached {p.stem}" if p.exists() else _save(p, train_affine(payload), t0)
    if kind == "latent":
        p = out / "runs" / f"{payload.stem()}.json"
        return f"cached {p.stem}" if p.exists() else _save(p, train_latent(payload, smoke), t0)
    if kind == "template":
        p = out / "runs" / f"{payload.stem()}.json"
        return f"cached {p.stem}" if p.exists() else _save(p, train_template(payload), t0)
    if kind == "scan":
        k, ds, norm = payload
        p = out / "runs" / f"scan__{k}__{ds}__{norm}.json"
        n_phi, batches = (3, 2) if smoke else (48, 100)
        return f"cached {p.stem}" if p.exists() else _save(p, scan_job(k, ds, norm, n_phi, batches), t0)
    if kind == "torque":
        ds, norm = payload
        p = out / "runs" / f"torque__{ds}__{norm}.json"
        return f"cached {p.stem}" if p.exists() else _save(p, torque_job(ds, norm, 3 if smoke else 400), t0)
    raise ValueError(kind)


def cmd_sweep(a):
    out = out_dir(a.smoke)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    set_mlp_runs(a.smoke)
    main, longs = affine_configs(a.smoke)
    jobs = ([("affine", c) for c in longs] + [("mlp", c) for c in skew_configs(a.smoke)] +
            [("template", c) for c in template_configs(a.smoke)] + [("scan", s) for s in SCANS] +
            [("affine", c) for c in main] +
            [("torque", (ds, n)) for ds in FIELD_SETS for n in FIELD_NORMS])     # longest first
    print(f"{len(jobs)} jobs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, k, p, a.smoke) for k, p in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {msg}", flush=True)


# ----------------------------------------------------------------- report
def ci(vals) -> tuple[float, float]:
    """Mean and the half-width of its 95% t interval."""
    return paired(list(vals), [0.0] * len(vals))


def fmt_ci(vals, spec=".3f") -> str:
    m, h = ci(vals)
    return f"{m:+{spec}} ± {h:{spec}}"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def report(smoke: bool):
    out = out_dir(smoke)
    runs = out / "runs"
    set_mlp_runs(smoke)
    md = ["# Experiment C: when does the curl make samples circulate?", "",
          "Exploratory (PLAN.md amendment 9). Script: `curl_toys.py`. 95% t intervals over seeds; "
          f"{len(SEEDS)} seeds per condition.", ""]

    # C1
    md += ["## C1: push of V along the rotation of a matched isotropic Gaussian", "",
           "Correlation E[V·u] / (RMS|V| RMS|u|), u = R90 (x − mean), in %. 0 for any gradient field.", "",
           "| data | " + " | ".join(FIELD_NORMS) + " |", "|---|" + "---|" * len(FIELD_NORMS)]
    for ds in FIELD_SETS:
        cells = []
        for n in FIELD_NORMS:
            r = 100 * np.asarray(load_json(runs / f"torque__{ds}__{n}.json")["rel"])
            m, h = ci(r)
            cells.append(f"{m:+.2f} ± {h:.2f}")
        md.append(f"| {ds} | " + " | ".join(cells) + " |")

    # C2
    main, longs = affine_configs(smoke)
    A = {c: load_json(runs / f"{c.stem()}.json") for c in main + longs}

    def group(cfgs, **kw):
        return [A[c] for c in cfgs if all(getattr(c, k) == v for k, v in kw.items())]

    def rates(rs):
        return [r["final"]["rate_per_1k"] for r in rs]

    def rot_verdict(v):
        m, h = ci(v)
        if abs(m) > h and abs(m) >= 0.05:
            return "rotates"
        return "does not rotate" if (abs(m) < 0.02 or abs(m) <= h) else "unclear"

    md += ["", "## C2: affine generator x = Aε + b (6,000 iterations)", "",
           "Rate: slope of the gauge angle φ (rotation factor of A) over the second half, rad per 1,000 iterations.", "",
           "| data | field | λ | rate | per seed | verdict | φ at the end (rad) | live MMD² |", "|---|---|---|---|---|---|---|---|"]
    rows = [(ds, n, 0.0) for ds in ("pinwheel", "pinwheel-mirror", "ring", "swissroll") for n in ("double", "none")]
    rows += [("pinwheel", "double", lam) for lam in (1e-3, 1e-2)]
    c2 = {}
    for ds, n, lam in rows:
        rs = group(main, dataset=ds, norm=n, lam=lam)
        v = rates(rs)
        c2[(ds, n, lam)] = v
        verdict = rot_verdict(v)
        if lam:
            verdict = "locks" if abs(np.mean(v)) < 0.02 else "does not lock"
        phis = [r["record"]["phi"][-1] for r in rs]
        md.append(f"| {ds} | {n} | {lam:g} | {fmt_ci(v)} | {' '.join(f'{x:+.3f}' for x in v)} | {verdict} | "
                  f"{min(phis):+.2f} .. {max(phis):+.2f} | {np.mean([r['final']['mmd2_live'] for r in rs]):.4f} |")
    pm, mm = np.mean(c2[("pinwheel", "double", 0.0)]), np.mean(c2[("pinwheel-mirror", "double", 0.0)])
    md += ["", f"- Pre-registered rule: the pinwheel {rot_verdict(c2[('pinwheel', 'double', 0.0)])}; "
           f"the mirror has the {'opposite' if pm * mm < 0 else 'same'} sign."]

    md += ["", "### Long runs (60,000 iterations): EMA of the weights", "",
           "Spread = mean singular value of the EMA's A over the live A's, averaged over the last 20%. "
           "Predicted: (1 − d) / |1 − d e^{iω}| from the same run's rate ω.", "",
           "| data | rate | " + " | ".join(f"spread, d = {d} (pred.)" for d in DECAYS) +
           " | MMD² live | MMD² EMA 0.9999 | W2 live | W2 EMA 0.9999 |", "|---|---|" + "---|" * (len(DECAYS) + 4)]
    ema_check = {}
    for ds in ("pinwheel", "ring"):
        rs = group(longs, dataset=ds)
        cells = []
        for d in DECAYS:
            meas = [r["final"][f"ema_ratio_{d}"] for r in rs]
            pred = [r["final"][f"ema_ratio_pred_{d}"] for r in rs]
            cells.append(f"{np.mean(meas):.3f} ({np.mean(pred):.3f})")
            ema_check[(ds, d)] = (meas, pred)
        f = lambda k: np.mean([r["final"][k] for r in rs])
        md.append(f"| {ds} | {fmt_ci(rates(rs))} | " + " | ".join(cells) +
                  f" | {f('mmd2_live'):.4f} | {f('mmd2_0.9999'):.4f} | {f('w2_live'):.3f} | {f('w2_0.9999'):.3f} |")
    meas, pred = ema_check[("pinwheel", 0.9999)]
    dev = np.nanmax(np.abs(np.asarray(meas) - np.asarray(pred))) if len(meas) else float("nan")
    md += ["", f"- Pre-registered rule (d = 0.9999, pinwheel): max |measured − predicted| over seeds = {dev:.3f}; "
           f"the prediction {'holds' if dev <= 0.1 else 'fails'} (threshold 0.1)."]

    # C3
    tcfgs = template_configs(smoke)
    T = {c: load_json(runs / f"{c.stem()}.json") for c in tcfgs}
    S = {s: load_json(runs / f"scan__{s[0]}__{s[1]}__{s[2]}.json") for s in SCANS}
    md += ["", "## C3: rigid rotation of a k-arm template against the 5-arm pinwheel", "",
           "Travel: change of φ over iterations 4,000-8,000, in periods 2π / lcm(5, k). Force: the scan's "
           "correlation of V with the rotation, over one period (min .. max, in %). MMD² over one period: the "
           "scan's min / mean / max at 48 angles. Cost of running = mean − min: a template that keeps turning "
           "spends equal time at every angle, so it averages the fit over the period instead of sitting at the best "
           "angle. (The MMD² logged during training is not used: the fixed evaluation samples are not exactly "
           "symmetric, so after many periods it tracks the absolute angle, not the phase; its correlation with "
           "the scan at the same phase is about 0.)", "",
           "| template | data | field | travel per seed | verdict | force min .. max | MMD² over one period (min / mean / max) | cost of running |",
           "|---|---|---|---|---|---|---|---|"]
    for kind, ds, n in SCANS:
        rs = [T[c] for c in tcfgs if (c.kind, c.dataset, c.norm) == (kind, ds, n)]
        tr = [r["final"]["travel_late"] for r in rs]
        verdict = "runs" if all(abs(t) >= 2 for t in tr) else "locks" if all(abs(t) < 1 for t in tr) else "mixed"
        sc = S[(kind, ds, n)]
        lo, mean, hi = min(sc["mmd2"]), float(np.mean(sc["mmd2"])), max(sc["mmd2"])
        cost = f"{mean - lo:+.4f}" + (f" ({100 * (mean - lo) / lo:+.1f}%)" if lo > 5e-3 else "")
        md.append(f"| {kind} | {ds} | {n} | {' '.join(f'{t:+.2f}' for t in tr)} | {verdict} | "
                  f"{100 * min(sc['force']):+.2f} .. {100 * max(sc['force']):+.2f} | {lo:.4f} / {mean:.4f} / {hi:.4f} | "
                  f"{cost if verdict == 'runs' else '— (locks)'} |")

    # C4
    md += ["", "## C4: 2D MLP (Experiment A setup) on chiral sets and their mirror images", "",
           "jac_skew = E[J21 − J12] / √(2 E‖J‖²_F): the sine of the map's mean tilt (0 for an OT map). "
           "`nonem` is the unnormalized, curl-free field rescaled to the double field's RMS.", "",
           "| data | variant | jac_skew | per seed | map asym. | OT gap / transport | W2 late |", "|---|---|---|---|---|---|---|"]
    skew = {}
    for c in skew_configs(smoke):
        r = de.load_run(c)
        skew.setdefault((c.dataset, c.name), []).append(r["final"])
    for ds in SKEW_SETS + ("ring",):
        for name, _ in de.SKEW_VARIANTS:
            if (ds, name) not in skew:
                continue
            fs = skew[(ds, name)]
            v = [f["jac_skew"] for f in fs]
            md.append(f"| {ds} | {name} | {fmt_ci(v)} | {' '.join(f'{x:+.3f}' for x in v)} | "
                      f"{np.mean([f['map_asym'] for f in fs]):.3f} | {np.mean([f['ot_gap_rel'] for f in fs]):.3f} | "
                      f"{np.mean([f['w2_late'] for f in fs]):.3f} |")
    md.append("")
    for a, b in (("swissroll", "swissroll-mirror"), ("pinwheel", "pinwheel-mirror")):
        va, vb = [f["jac_skew"] for f in skew[(a, "skew-lam1e-02")]], [f["jac_skew"] for f in skew[(b, "skew-lam1e-02")]]
        (ma, ha), (mb, hb) = ci(va), ci(vb)
        chiral = abs(ma) > ha and abs(mb) > hb and ma * mb < 0
        na = abs(np.mean([f["jac_skew"] for f in skew[(a, "skew-nonem-lam1e-02")]]))
        nb = abs(np.mean([f["jac_skew"] for f in skew[(b, "skew-nonem-lam1e-02")]]))
        curl = chiral and na < 0.5 * abs(ma) and nb < 0.5 * abs(mb)
        md.append(f"- {a} / {b}, λ = 0.01: tilt {ma:+.3f} / {mb:+.3f}; "
                  f"{'chiral' if chiral else 'not chiral'} by the pre-registered rule; curl-free field |tilt| "
                  f"{na:.3f} / {nb:.3f}; {'curl-driven' if curl else 'not curl-driven'}.")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    figure(out, A, main, longs, T, tcfgs, S, skew)
    print(f"wrote {out / 'summary.md'} and {out / 'curl_toys.png'}")


def figure(out, A, main, longs, T, tcfgs, S, skew):
    plt = de._plt()
    blue, orange, green, yellow, pink = de.SERIES[:5]
    ref = de.INK2                                   # curl-free reference, gray
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4))

    def lines(ax, rs, color, label, key_x="it", key_y="phi", scale=1.0):
        for i, r in enumerate(rs):
            ax.plot(np.asarray(r["record"][key_x]) / 1000, np.asarray(r["record"][key_y]) * scale, color=color,
                    lw=1.2, alpha=0.85, label=label if i == 0 else None)

    # (a) C2 map angle
    ax = axs[0, 0]
    for (ds, n), col, lab in [(("pinwheel", "double"), blue, "pinwheel, double softmax"),
                              (("pinwheel-mirror", "double"), orange, "mirrored pinwheel, double softmax"),
                              (("ring", "double"), green, "ring (achiral), double softmax"),
                              (("pinwheel", "none"), ref, "pinwheel, curl-free field")]:
        lines(ax, [A[c] for c in main if (c.dataset, c.norm, c.lam) == (ds, n, 0.0)], col, lab)
    ax.set(title="a  Affine generator: the map keeps rotating", xlabel="iteration (thousands)",
           ylabel="gauge angle φ of A (rad)")
    ax.legend(loc="lower left", fontsize=7.5)
    # (b) C2 transport penalty
    ax = axs[0, 1]
    for lam, col, lab in [(0.0, blue, "λ = 0"), (1e-3, yellow, "λ = 1e-3"), (1e-2, pink, "λ = 1e-2")]:
        lines(ax, [A[c] for c in main if (c.dataset, c.norm, c.lam) == ("pinwheel", "double", lam)], col, lab)
    ax.set(title="b  λ = 0.01 locks the rotation, at a tilt (pinwheel)", xlabel="iteration (thousands)",
           ylabel="gauge angle φ of A (rad)")
    ax.legend(loc="lower left", fontsize=7.5)
    # (c) C2 EMA spread
    ax = axs[0, 2]
    xs = np.array([1 - d for d in DECAYS])
    for ds, col, lab in [("pinwheel", blue, "pinwheel"), ("ring", green, "ring")]:
        rs = [A[c] for c in longs if c.dataset == ds]
        for j, r in enumerate(rs):
            meas = [r["final"][f"ema_ratio_{d}"] for d in DECAYS]
            ax.plot(xs * (1 + 0.06 * (j - 2)), meas, "o", ms=5, color=col, mec="white", mew=0.8,
                    label=f"{lab}, measured" if j == 0 else None)
        om = abs(np.mean([r["final"]["rate_per_1k"] for r in rs])) / 1000
        grid = np.logspace(-4.2, -1.8, 60)
        ax.plot(grid, [ema_spread_predicted(1 - e, om) for e in grid], color=col, lw=1.2,
                label=f"{lab}, predicted from its rate")
    ax.set_xscale("log")
    ax.set(title="c  EMA of a rotating map shrinks the samples", xlabel="1 − EMA decay",
           ylabel="EMA spread / live spread", ylim=(0, 1.08))
    ax.legend(loc="lower right", fontsize=7.5)
    # (d) C3 travel
    ax = axs[1, 0]
    for (kind, ds, n), col, lab in [(("arms7", "pinwheel", "double"), blue, "7 arms, double softmax"),
                                    (("arms7", "pinwheel-mirror", "double"), orange, "7 arms, mirrored data"),
                                    (("arms7", "pinwheel", "none"), ref, "7 arms, curl-free field"),
                                    (("arms5", "pinwheel", "double"), green, "5 arms, double softmax")]:
        rs = [T[c] for c in tcfgs if (c.kind, c.dataset, c.norm) == (kind, ds, n)]
        lines(ax, rs, col, lab, scale=1 / period(kind))
    ax.set(title="d  Rigid template: locks, or keeps turning", xlabel="iteration (thousands)",
           ylabel="template angle (periods)")
    ax.legend(loc="best", fontsize=7.5)
    # (e) C3 force over one period
    ax = axs[1, 1]
    for n, col, lab in [("double", blue, "double softmax"), ("none", ref, "curl-free field")]:
        sc = S[("arms7", "pinwheel", n)]
        ph = np.asarray(sc["phi"]) / period("arms7")
        f, se = 100 * np.asarray(sc["force"]), 100 * np.asarray(sc["force_se"])
        ax.fill_between(ph, f - 1.96 * se, f + 1.96 * se, color=col, alpha=0.18, lw=0)
        ax.plot(ph, f, color=col, lw=1.5, label=lab)
    ax.axhline(0, color=de.INK, lw=0.8)
    ax.set(title="e  Force on the angle (7 arms): no zero → no rest", xlabel="template angle (periods)",
           ylabel="corr(V, rotation) (%)")
    ax.legend(loc="lower right", fontsize=7.5)
    # (f) C4 signed tilt
    ax = axs[1, 2]
    sets = SKEW_SETS + ("ring",)
    for k, (name, col, lab) in enumerate([("skew-lam1e-02", blue, "double softmax, λ = 0.01"),
                                          ("skew-nonem-lam1e-02", ref, "curl-free field (same RMS), λ = 0.01")]):
        for i, ds in enumerate(sets):
            if (ds, name) not in skew:
                continue
            v = [f["jac_skew"] for f in skew[(ds, name)]]
            ax.plot(np.full(len(v), i + (k - 0.5) * 0.3), v, "o", ms=5, color=col, mec="white", mew=0.8,
                    label=lab if i == 0 else None)
    ax.axhline(0, color=de.INK, lw=0.8)
    ax.set_xticks(range(len(sets)), [s.replace("-mirror", "\nmirror") for s in sets])
    ax.set(title="f  2D MLP, λ = 0.01: no tilt set by handedness", ylabel="jac_skew (sine of mean tilt)")
    top = max(abs(f["jac_skew"]) for k in skew for f in skew[k] if k[1] != "skew-base")
    ax.set_ylim(-1.15 * top, 2.0 * top)                 # headroom above the points for the legend
    ax.legend(loc="upper center", fontsize=7.5)
    for ax in axs.flat:
        de._grid(ax)
    fig.tight_layout()
    fig.savefig(out / "curl_toys.png", dpi=160)
    plt.close(fig)

# ----------------------------------------------------------------- C5: mitigations and the long EMA
MITIGATIONS = [("none (C2)", {}),
               ("λ = 0.01", {"lam": 1e-2}),
               ("λ = 1e-3", {"lam": 1e-3}),
               ("λ = 0.01, annealed over the last 20%", {"lam": 1e-2, "lam_anneal": True}),
               ("λ = 0.01, first half only", {"lam": 1e-2, "lam_stop": 0.5}),
               ("Heun, η = 1", {"integrator": "heun"}),
               ("EMA-pull, matched, β = 0.1", {"pull_beta": 0.1}),
               ("curl-free field", {"norm": "none"})]


def mitigation_configs(smoke: bool) -> list:
    it = iters_of(60000, smoke, 300)
    return [(name, Affine("pinwheel", kw.get("norm", "double"), s, it,
                          **{k: v for k, v in kw.items() if k != "norm"})) for name, kw in MITIGATIONS for s in SEEDS]


def cmd_mitigate(a):
    out = out_dir(a.smoke)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    cfgs = sorted([c for _, c in mitigation_configs(a.smoke)], key=lambda c: c.integrator != "heun")   # slowest first
    print(f"{len(cfgs)} runs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, "affine", c, a.smoke) for c in cfgs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{i}/{len(cfgs)} {time.time() - t0:.0f}s] {msg}", flush=True)
    report_mitigations(a.smoke)


def report_mitigations(smoke: bool):
    out = out_dir(smoke)
    rows, curves = [], {}
    for name, _ in MITIGATIONS:
        rs = [load_json(out / "runs" / f"{c.stem()}.json") for n, c in mitigation_configs(smoke) if n == name]
        end, rate, last10 = [], [], []
        for r in rs:
            rec = r["record"]
            it, ph = np.asarray(rec["it"]), np.asarray(rec["phi"])
            end.append(float(np.mean(rec["ema_sv"]["0.9999"][-1]) / np.mean(rec["sv"][-1])))
            rate.append(1000 * late_slope(it, ph))
            last10.append(float(ph[-1] - ph[it >= it[-1] - it[-1] // 6][0]))
        f = lambda k: [r["final"][k] for r in rs]
        m = float(np.mean(end))
        verdict = "fixes" if m >= 0.9 else "partly" if m >= 0.5 else "does not help"
        rows.append((name, rate, last10, end, f("mmd2_live"), f("mmd2_0.9999"), f("w2_live"), f("w2_0.9999"), verdict))
        curves[name] = [list(zip(r["record"]["it"][::5], r["record"]["phi"][::5])) for r in rs]
    md = ["# C5: does a curl mitigation save the long weight average?", "",
          "Exploratory (PLAN.md amendment 10). Affine generator on the pinwheel, double-softmax field unless noted, "
          f"{mitigation_configs(smoke)[0][1].iters:,} iterations, {len(SEEDS)} seeds; ± is a 95% t interval.", "",
          "Spread: the decay-0.9999 EMA's mean singular value over the live model's, at the final iteration. "
          "Rule: fixes ≥ 0.9, partly 0.5-0.9, does not help < 0.5.", "",
          "| mitigation | rate, 2nd half (rad / 1k it.) | turn over the last 1/6 (rad) | EMA 0.9999 spread | verdict "
          "| MMD² live | MMD² EMA | W2 live | W2 EMA |", "|---|---|---|---|---|---|---|---|---|"]
    for name, rate, last10, end, ml, me, wl, we, v in rows:
        md.append(f"| {name} | {fmt_ci(rate)} | {fmt_ci(last10, '.2f')} | {np.mean(end):.3f} ({min(end):.2f}-{max(end):.2f}) | "
                  f"{v} | {np.mean(ml):.4f} ± {np.std(ml):.4f} | {np.mean(me):.4f} | {np.mean(wl):.3f} | {np.mean(we):.3f} |")
    (out / "ema_mitigation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plt = de._plt()
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    colors = [de.INK2] + de.SERIES[:7]
    ax = axs[0]
    for (name, _), color in zip(MITIGATIONS, colors):
        for j, cv in enumerate(curves[name]):
            cv = np.asarray(cv)
            ax.plot(cv[:, 0] / 1000, cv[:, 1], color=color, lw=1.1, alpha=0.85, label=name if j == 0 else None)
    ax.set(title="Map angle during training (pinwheel)", xlabel="iteration (thousands)", ylabel="gauge angle φ (rad)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axs[1]
    for i, ((name, *_rest), color) in enumerate(zip(rows, colors)):
        end = _rest[2]
        ax.plot(end, np.full(len(end), i), "o", ms=6, color=color, mec="white", mew=0.8)
    ax.axvline(0.9, color=de.INK, lw=0.8)
    ax.axvline(0.5, color=de.GRAY, lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(title="Spread of the decay-0.9999 EMA at the end", xlabel="EMA spread / live spread", xlim=(0, 1.05))
    for ax in axs:
        de._grid(ax)
    fig.tight_layout()
    fig.savefig(out / "ema_mitigation.png", dpi=160)
    plt.close(fig)
    print(f"wrote {out / 'ema_mitigation.md'} and {out / 'ema_mitigation.png'}")


# ----------------------------------------------------------------- C6: 16-d MNIST latents
@dataclass(frozen=True)
class Latent:
    gen: str                        # "affine" or "mlp"
    norm: str = "double"            # or "none-m": curl-free, rescaled to the double field's RMS each batch
    seed: int = 0
    iters: int = 60000
    task: str = "mnist"

    def stem(self) -> str:
        return f"latent__{self.task}__{self.gen}__{self.norm}__it{self.iters}__s{self.seed}"


class AffineGen(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.A = torch.nn.Parameter(torch.eye(d) + 0.1 * torch.randn(d, d))
        self.b = torch.nn.Parameter(torch.zeros(d))

    def forward(self, e):
        return e @ self.A.T + self.b


def _polar(A) -> np.ndarray:
    U, _, Vh = torch.linalg.svd(A.detach().double())
    return (U @ Vh).numpy()


def field_rotation_share(task, gen, norm: str, n_q: int, seed: int) -> float:
    """||J - J^T||_F / ||J + J^T||_F of the drift field (batch frozen) at n_q generated points, pooled."""
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        x = gen(torch.randn(256, task.d, generator=g)).double()
        q = gen(torch.randn(n_q, task.d, generator=g)).double()
    y = task.sample(256, g).double()
    num = den = 0.0
    for i in range(n_q):
        J = torch.autograd.functional.jacobian(lambda qq: de.field_at(qq[None], x, y, task.taus, norm)[0], q[i])
        num += float(((J - J.T) ** 2).sum())
        den += float(((J + J.T) ** 2).sum())
    return math.sqrt(num / den) if den else float("nan")


def train_latent(cfg: Latent, smoke: bool) -> dict:
    import copy
    import extensions as ex
    from scipy.linalg import logm
    task = ex.MnistTask(cfg.task)
    d = task.d
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    gen = AffineGen(d) if cfg.gen == "affine" else ex.mlp(d, 512)
    opt = torch.optim.AdamW(gen.parameters(), lr=1e-3, weight_decay=0.01)
    emas = {dc: copy.deepcopy(gen).requires_grad_(False) for dc in DECAYS}
    probes = torch.randn(1000, d, generator=torch.Generator().manual_seed(4242))
    snap = 10 if smoke else 500
    fd_every = cfg.iters // 2 if smoke else cfg.iters // 12
    P, Rs, its, fd_curve = [], [], [], []
    for it in range(1, cfg.iters + 1):
        eps = torch.randn(256, d, generator=g)
        y = task.sample(256, g)
        x = gen(eps)
        xd = x.detach()
        with torch.no_grad():
            V = compute_V(xd, y, xd, task.taus, cfg.norm)
        loss = ((x - (xd + V)) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for dc, m in emas.items():
                for pe, pp in zip(m.parameters(), gen.parameters()):
                    pe.lerp_(pp, 1 - dc)
            if it % snap == 0:
                its.append(it)
                P.append(gen(probes).numpy().astype(np.float32))
                if cfg.gen == "affine":
                    Rs.append(_polar(gen.A))
        if it % fd_every == 0 and it >= cfg.iters // 2:
            fd_curve.append([it, task.evaluate(gen)["fd"], task.evaluate(emas[0.9999])["fd"]])
    its, P = np.asarray(its), np.stack(P)
    late = its >= cfg.iters // 2
    PL = P[late]
    with torch.no_grad():
        live_out = gen(task.eps_eval)
    spread = float(live_out.var(0).sum().sqrt())
    D = {}
    for L in (1, 2, 4, 8, 16):
        if L < len(PL):
            D[L * snap] = float(np.linalg.norm(PL[L:] - PL[:-L], axis=-1).mean() / spread)
    xs = [k for k in D if k <= 8 * snap]
    final = {"spread_live": spread, "D": {str(k): v for k, v in D.items()},
             "alpha": float(np.polyfit(np.log(xs), np.log([D[k] for k in xs]), 1)[0])}
    curves = {"fd": fd_curve}
    if cfg.gen == "affine":
        RL = [r for r, l in zip(Rs, late) if l]
        steps = []
        for k in range(len(RL) - 1):
            st = np.real(logm(RL[k + 1] @ RL[k].T))
            steps.append((st - st.T) / 2)
        cum = np.cumsum(steps, 0)
        norms = [float(np.linalg.norm(st)) for st in steps]
        span = (its[late][-1] - its[late][0]) / 1000
        final["rot_net_rate"] = float(np.linalg.norm(cum[-1]) / math.sqrt(2) / span)
        final["rot_path_rate"] = float(sum(norms) / math.sqrt(2) / span)
        final["rot_coherence"] = float(np.linalg.norm(cum[-1]) / sum(norms))
        theta = np.sort(np.abs(np.linalg.eigvals(cum[-1]).imag))[::-1][::2]
        final["rot_plane_angles"] = [round(float(t), 4) for t in theta]
        curves["rot_net"] = [[int(i), float(np.linalg.norm(c) / math.sqrt(2))] for i, c in zip(its[late][1:], cum)]
    for dc, m in emas.items():
        with torch.no_grad():
            final[f"ema_spread_{dc}"] = float(m(task.eps_eval).var(0).sum().sqrt()) / spread
    keep = ("fd", "w2", "mmd2", "class_kl")
    final.update({f"{k}_live": v for k, v in task.evaluate(gen).items() if k in keep})
    for dc in (0.999, 0.9999):
        final.update({f"{k}_ema{dc}": v for k, v in task.evaluate(emas[dc]).items() if k in keep})
    final["field_rot_share"] = field_rotation_share(task, gen, "double" if cfg.norm == "double" else "none",
                                                    10 if smoke else 100, cfg.seed)
    with torch.no_grad():
        z = task.eps_eval[:8]
        samples = {k: (task.decode(m(z)).clamp(0, 1) * 255).round().to(torch.uint8).reshape(8, -1).tolist()
                   for k, m in (("live", gen), ("ema", emas[0.9999]))}
    return {"config": asdict(cfg), "final": final, "curves": curves, "samples": samples}


def latent_configs(smoke: bool) -> list:
    it = iters_of(60000, smoke, 400)
    return [Latent(gen, norm, s, it) for gen in ("affine", "mlp") for norm in ("double", "none-m") for s in (0, 1, 2)]


def cmd_latent(a):
    out = out_dir(a.smoke)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    cfgs = sorted(latent_configs(a.smoke), key=lambda c: c.gen != "mlp")              # slowest first
    print(f"{len(cfgs)} runs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, "latent", c, a.smoke) for c in cfgs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{i}/{len(cfgs)} {time.time() - t0:.0f}s] {msg}", flush=True)
    report_latent(a.smoke)


def report_latent(smoke: bool):
    out = out_dir(smoke)
    conds = [("affine", "double"), ("affine", "none-m"), ("mlp", "double"), ("mlp", "none-m")]
    R = {c: [load_json(out / "runs" / f"{cfg.stem()}.json") for cfg in latent_configs(smoke) if (cfg.gen, cfg.norm) == c]
         for c in conds}
    name = {"double": "double softmax", "none-m": "curl-free"}
    md = ["# C6: does the stirring happen in 16 dimensions? (MNIST autoencoder latents)", "",
          f"Exploratory (PLAN.md amendment 11). {latent_configs(smoke)[0].iters:,} iterations, 3 seeds; ± is a 95% t "
          "interval. Late window: the second half.", "",
          "- α: slope of log D(Δ) against log Δ for Δ = 500-4,000 iterations, where D is the mean displacement of 1,000 "
          "fixed probe outputs over a lag Δ, relative to the outputs' RMS spread. About 1 is a steady drift, 0.5 a "
          "random walk, 0 jitter around a fixed map.",
          "- Net rotation (affine only): the summed late rotation steps of A's rotation factor, in rad per 1,000 "
          "iterations; coherence 1 is a steady turn in fixed planes.",
          "- Field rotation share: ‖J − Jᵀ‖_F / ‖J + Jᵀ‖_F of the drift field at 100 generated samples (0 for a "
          "gradient field).",
          "- EMA spread: √tr Cov of the EMA generator's outputs over the live one's.", "",
          "| generator | field | α | D(4,000) / spread | net rotation (rad / 1k it.); coherence | field rotation share "
          "| EMA spread 0.999 / 0.9999 | FD live → EMA 0.9999 | latent W2 live → EMA 0.9999 | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        fs = [r["final"] for r in R[c]]
        g = lambda k: [f[k] for f in fs]
        alpha = float(np.mean(g("alpha")))
        stir = "steady stirring" if alpha >= 0.8 else "wandering" if alpha >= 0.3 else "settled"
        if c[0] == "affine" and stir == "steady stirring" and np.mean(g("rot_coherence")) < 0.8:
            stir = "wandering"
        d4 = [f["D"].get(str(8 * (10 if smoke else 500)), float("nan")) for f in fs]
        rot = (f"{fmt_ci(g('rot_net_rate'))}; {np.mean(g('rot_coherence')):.2f}" if c[0] == "affine" else "—")
        fd_l, fd_e = g("fd_live"), g("fd_ema0.9999")
        harm = np.mean(g("ema_spread_0.9999")) < 0.9 and np.mean(fd_e) - np.mean(fd_l) > np.std(fd_l)
        md.append(f"| {c[0]} | {name[c[1]]} | {fmt_ci(g('alpha'), '.2f')} | {np.mean(d4):.3f} | {rot} | "
                  f"{np.mean(g('field_rot_share')):.3f} | {np.mean(g('ema_spread_0.999')):.3f} / "
                  f"{np.mean(g('ema_spread_0.9999')):.3f} | {np.mean(fd_l):.1f} → {np.mean(fd_e):.1f} | "
                  f"{np.mean(g('w2_live')):.3f} → {np.mean(g('w2_ema0.9999')):.3f} | {stir}"
                  f"{'; long-EMA harm' if harm else ''} |")
    md += ["", "Affine net-rotation plane angles (rad over the late window, largest first, seed 0): " +
           "; ".join(f"{name[n]}: {R[('affine', n)][0]['final']['rot_plane_angles'][:4]}" for n in ("double", "none-m"))]
    (out / "latent.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    plt = de._plt()
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    colors = {("affine", "double"): de.SERIES[0], ("affine", "none-m"): de.SERIES[2],
              ("mlp", "double"): de.SERIES[1], ("mlp", "none-m"): de.INK2}
    label = lambda c: f"{c[0]}, {name[c[1]]}"
    ax = fig.add_subplot(gs[0, 0])
    for c in conds:
        Ds = [r["final"]["D"] for r in R[c]]
        ks = sorted(int(k) for k in Ds[0])
        ax.plot(ks, [np.mean([Dd[str(k)] for Dd in Ds]) for k in ks], "o-", color=colors[c], lw=1.6, ms=4, label=label(c))
    k0 = np.array([500, 8000])
    ax.plot(k0, 0.02 * (k0 / 500), color=de.GRAY, lw=1)
    ax.plot(k0, 0.02 * (k0 / 500) ** 0.5, color=de.GRAY, lw=1)
    ax.text(8000, 0.02 * 16, "slope 1: drift", fontsize=7.5, color=de.INK2, ha="right", va="bottom")
    ax.text(8000, 0.02 * 4, "slope ½: random walk", fontsize=7.5, color=de.INK2, ha="right", va="top")
    ax.set(xscale="log", yscale="log", title="Map motion: probe displacement vs lag", xlabel="lag (iterations)",
           ylabel="displacement / output spread")
    ax.legend(fontsize=7.5)
    ax = fig.add_subplot(gs[0, 1])
    for c in conds[:2]:
        for j, r in enumerate(R[c]):
            cv = np.asarray(r["curves"]["rot_net"])
            ax.plot(cv[:, 0] / 1000, cv[:, 1], color=colors[c], lw=1.3, label=label(c) if j == 0 else None)
    ax.set(title="Affine generator: net rotation in the late window", xlabel="iteration (thousands)",
           ylabel="net rotation of A (rad, all planes)")
    ax.legend(fontsize=7.5)
    ax = fig.add_subplot(gs[0, 2])
    for c in conds:
        cv = np.mean([np.asarray(r["curves"]["fd"]) for r in R[c]], 0)
        ax.plot(cv[:, 0] / 1000, cv[:, 1], color=colors[c], lw=2, label=f"{label(c)}: model")
        ax.plot(cv[:, 0] / 1000, cv[:, 2], color=colors[c], lw=1, ls=(0, (4, 2)), label="… its EMA 0.9999")
    ax.set(title="FD of the model and of its long weight average", xlabel="iteration (thousands)", ylabel="FD (lower is better)")
    ax.legend(fontsize=6.5, ncol=2)
    ax = fig.add_subplot(gs[1, :])
    rows = []
    for c in conds:
        smp = R[c][0]["samples"]
        for k in ("live", "ema"):
            rows.append((f"{label(c)}: {'model' if k == 'live' else 'EMA 0.9999'}",
                         np.concatenate([np.asarray(im, dtype=np.uint8).reshape(28, 28) for im in smp[k]], 1)))
    mosaic = np.concatenate([r[1] for r in rows], 0)
    ax.imshow(255 - mosaic, cmap="gray", vmin=0, vmax=255)
    ax.set_yticks([14 + 28 * i for i in range(len(rows))], [r[0] for r in rows], fontsize=8)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("The same 8 noise vectors decoded at the end (seed 0): model vs its long weight average", fontsize=9)
    for a_ in fig.axes[:3]:
        de._grid(a_)
    fig.tight_layout()
    fig.savefig(out / "latent.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'latent.md'} and {out / 'latent.png'}")


# ----------------------------------------------------------------- data for the visualization page
VIZ_SETS = ("pinwheel", "pinwheel-mirror", "ring")


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def viz_field(ds: str, batches: int = 40) -> dict:
    """For q = the isotropic Gaussian matched to the data (the affine toy's fit): the field one more sample
    feels (averaged over frozen batches), its curl over the RMS divergence at q's samples, and the mean push
    along circles around the data's mean (V . tangent, counterclockwise positive, % of RMS|V| at q)."""
    g = torch.Generator().manual_seed(21)
    y_all = sample_data(ds, 20000, g)
    m = y_all.mean(0)
    c = float(((y_all - m) ** 2).sum(1).mean().div(2).sqrt())
    n, lo, hi = 41, -3.3, 3.3
    ax = torch.linspace(lo, hi, n)
    gx, gy = torch.meshgrid(ax, ax, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1) + m
    radii = torch.arange(0.2, 3.25, 0.1)
    th = torch.linspace(0, 2 * math.pi, 241)[:-1]
    circ = torch.cat([m + r * torch.stack([th.cos(), th.sin()], 1) for r in radii])
    tang = torch.cat([torch.stack([-th.sin(), th.cos()], 1) for _ in radii])
    sup = m + c * torch.randn(1000, 2, generator=g)
    out = {"mean": _r(m), "c": c, "grid": {"lo": lo, "hi": hi, "n": n}, "radii": _r(radii, 2), "fields": {}}
    for norm in ("double", "none"):
        V = torch.zeros(len(grid), 2, dtype=torch.float64)
        curl = torch.zeros(len(grid), dtype=torch.float64)
        Vc = torch.zeros(len(circ), 2, dtype=torch.float64)
        Vs2, div2 = 0.0, 0.0
        for _ in range(batches):
            x = m + c * torch.randn(256, 2, generator=g)
            y = sample_data(ds, 256, g)
            v, cu, _ = de.field_derivs(grid, x, y, norm=norm)
            V += v / batches
            curl += cu / batches
            vs, _, dv = de.field_derivs(sup, x, y, norm=norm)
            Vs2 += float((vs ** 2).sum(1).mean()) / batches
            div2 += float((dv ** 2).mean()) / batches
            with torch.no_grad():
                Vc += de.field_at(circ.double(), x.double(), y.double(), norm=norm) / batches
        rmsV, rmsdiv = math.sqrt(Vs2), math.sqrt(div2)
        push = ((Vc * tang).sum(1).reshape(len(radii), -1).mean(1) / rmsV * 100)
        out["fields"][norm] = {"V": _r(V / rmsV, 3), "curl": _r(curl / rmsdiv, 3), "push": _r(push, 3),
                               "rmsV": rmsV, "rmsdiv": rmsdiv}
    gd = torch.Generator().manual_seed(5)
    out["data"] = _r(sample_data(ds, 700, gd), 3)
    out["q"] = _r(m + c * torch.randn(300, 2, generator=gd), 3)
    return {"ds": ds, **out}


def viz_toy(norm: str) -> dict:
    cfg = Affine("pinwheel", norm, 0, 60000)
    res = train_affine(cfg, snap_every=250)
    return {"norm": norm, "snaps": res["snaps"], "final": res["final"]}


def _clean(o):
    """NaN is not JSON: write it as null."""
    if isinstance(o, float):
        return None if math.isnan(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def cmd_viz_c5(a):
    """Add C5 (the mitigations) to results/curl/viz.json: per seed, the decay-0.9999 EMA's spread relative to
    the live model and the map angle every 1,000 iterations, plus the end-of-training fit."""
    out = out_dir(False)
    res = json.loads((out / "viz.json").read_text())
    c5 = []
    for name, _ in MITIGATIONS:
        rs = [load_json(out / "runs" / f"{c.stem()}.json") for n, c in mitigation_configs(False) if n == name]
        spread, angle, end = [], [], []
        for r in rs:
            rec = r["record"]
            sv, ev = np.asarray(rec["sv"]).mean(1), np.asarray(rec["ema_sv"]["0.9999"]).mean(1)
            idx = range(9, len(rec["it"]), 10)                           # every 1,000 iterations
            spread.append([[rec["it"][i], round(float(ev[i] / sv[i]), 4)] for i in idx])
            angle.append([[rec["it"][i], round(float(rec["phi"][i]), 4)] for i in idx])
            end.append(round(float(ev[-1] / sv[-1]), 4))
        f = lambda k: float(np.mean([r["final"][k] for r in rs]))
        m = float(np.mean(end))
        verdict = "fixes" if m >= 0.9 else "partly" if m >= 0.5 else "does not help"
        if verdict == "fixes" and f("mmd2_0.9999") > 1.1 * f("mmd2_live"):
            verdict = "fixes by the rule, but leaks"
        c5.append({"name": name, "verdict": verdict, "spread": spread, "angle": angle, "end": end,
                   "mmd_live": f("mmd2_live"), "mmd_ema": f("mmd2_0.9999"), "w2_live": f("w2_live"), "w2_ema": f("w2_0.9999")})
    res["c5"] = c5
    (out / "viz.json").write_text(json.dumps(_clean(res), separators=(",", ":"), allow_nan=False))
    print("\n".join(f"{c['name']}: end spread {np.mean(c['end']):.3f}, {c['verdict']}" for c in c5))
    print(f"added c5 to {out / 'viz.json'}")


def viz_job(kind: str, arg):
    torch.set_num_threads(1)
    return viz_field(arg) if kind == "field" else viz_toy(arg)


def cmd_viz(a):
    """results/curl/viz.json: everything the visualization page draws (new field and snapshot runs, plus
    curves from the cached Experiment C runs)."""
    runs = out_dir(False) / "runs"
    jobs = [("toy", "double"), ("toy", "none")] + [("field", ds) for ds in VIZ_SETS]
    res = {"fields": {}, "toy": {}}
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(viz_job, k, v): (k, v) for k, v in jobs}
        for fut in as_completed(futs):
            k, v = futs[fut]
            r = fut.result()
            (res["fields"] if k == "field" else res["toy"])[v] = r
            print(f"done {k} {v}", flush=True)
    ge = torch.Generator().manual_seed(3)
    res["eps"] = _r(torch.randn(600, 2, generator=ge), 3)
    res["pinwheel"] = _r(sample_data("pinwheel", 700, torch.Generator().manual_seed(5)), 3)

    def trace(p, key="phi", every=10):
        r = load_json(p)["record"]
        return [[int(i), round(float(v), 4)] for i, v in zip(r["it"][::every], r[key][::every])]
    res["angle"] = {f"{ds}|{norm}|{lam:g}": [trace(runs / f"{Affine(ds, norm, s, 6000, lam).stem()}.json") for s in SEEDS]
                    for ds, norm, lam in [("pinwheel", "double", 0.0), ("pinwheel-mirror", "double", 0.0),
                                          ("ring", "double", 0.0), ("pinwheel", "none", 0.0),
                                          ("pinwheel", "double", 1e-3), ("pinwheel", "double", 1e-2)]}
    longs = [load_json(runs / f"{Affine(ds, 'double', s, 60000).stem()}.json")["final"]
             for ds in ("pinwheel", "ring") for s in SEEDS]
    res["ema"] = {"decays": list(DECAYS),
                  "pinwheel": [[f[f"ema_ratio_{d}"] for d in DECAYS] for f in longs[:len(SEEDS)]],
                  "ring": [[f[f"ema_ratio_{d}"] for d in DECAYS] for f in longs[len(SEEDS):]],
                  "rate_pinwheel": float(np.mean([f["rate_per_1k"] for f in longs[:len(SEEDS)]])),
                  "mmd2": {k: float(np.mean([f[k] for f in longs[:len(SEEDS)]])) for k in ("mmd2_live", "mmd2_0.9999")}}
    gt = torch.Generator().manual_seed(4)
    res["template"] = {"period": period("arms7"), "pts": _r(template("arms7", "pinwheel", 600, gt), 3),
                       "double": trace(runs / f"{Template('arms7', 'pinwheel', 'double', 0).stem()}.json", every=2),
                       "none": trace(runs / f"{Template('arms7', 'pinwheel', 'none', 0).stem()}.json", every=2)}
    (out_dir(False) / "viz.json").write_text(json.dumps(_clean(res), separators=(",", ":"), allow_nan=False))
    print(f"wrote {out_dir(False) / 'viz.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=cmd_sweep)
    s = sub.add_parser("mitigate", help="C5: mitigations against the long-EMA shrink (runs + report)")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=cmd_mitigate)
    s = sub.add_parser("latent", help="C6: stirring and the long EMA on 16-d MNIST latents (runs + report)")
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=cmd_latent)
    s = sub.add_parser("viz-c5", help="add the C5 mitigation curves to results/curl/viz.json")
    s.set_defaults(func=cmd_viz_c5)
    s = sub.add_parser("viz", help="results/curl/viz.json for the visualization page")
    s.add_argument("--workers", type=int, default=5)
    s.set_defaults(func=cmd_viz)
    s = sub.add_parser("report")
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=lambda a: report(a.smoke))
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
