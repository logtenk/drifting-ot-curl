#!/usr/bin/env python
"""Experiment C7 (exploratory, docs/PLAN.md amendment 12): what is the late map motion on 16-d image latents,
and does it hurt a long weight average beyond plain lag?

C6 found that an MLP's map keeps moving late in training ("back and forth", displacement slope 0.28 over
lags of 500-4,000) while its decay-0.9999 weight average still fits. Three questions it left open:

  motion    Is the motion bounded jitter, diffusion, or drift? Mean-squared displacement MSD(lag) of fixed
            probe outputs over lags of 10-30,000 iterations, past the long EMA's horizon (10^4).
  spin      Is some 2-D plane of the output space quietly spinning under the noise? The antisymmetric part
            of the probes' lag covariance, with its plane chosen on one half of the window and its rotation
            measured on the other (cross-validated, so noise averages to 0).
  average   Does the long weight average pay for the motion beyond lag? Its fit against the EMA-weighted
            mean fit of the live checkpoints it averages, and against an EMA of the outputs (what averaging
            would do to a linear generator).

Generators: affine (positive control, C6), MLPs of width 16 and 64 (capacity-limited, the drift never
vanishes) and 512 (C6's). Fields: the double softmax, the size-matched curl-free field, and the double
softmax with the transport penalty lambda = 0.01.

Run from the repository root, after `experiments/extensions.py mnist-prep` for both data sets:

    python experiments/map_motion.py run --task mnist --workers 32       # 36 runs + report, results/motion/
    python experiments/map_motion.py connect --task mnist --workers 32   # weight vs output midpoints
    python experiments/map_motion.py run --task fmnist --workers 32      # the same for Fashion-MNIST
    python experiments/map_motion.py connect --task fmnist --workers 32
    C7_DEVICE=cuda python experiments/map_motion.py run --task fmnist --gens mlp2048 --workers 9  # width 2048
    python experiments/map_motion.py connect --task fmnist --workers 9
    python experiments/map_motion.py longavg --workers 32                # uniform averages over long windows
    python experiments/map_motion.py fieldgeom                           # where the curl lives
    python experiments/map_motion.py torque                              # C1's push in 16-d
    python experiments/map_motion.py pullback --points 10                # feature-space check (see cmd_pullback)
    python experiments/map_motion.py report                              # tables and figures, results/motion/
    python experiments/map_motion.py overview                            # overview, mnist_vs_fmnist, overview_samples
    python experiments/map_motion.py run --task mnist --smoke            # tiny versions into results/motion_smoke/
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

import drifting_experiments as de
from drifting_experiments import compute_V, mmd2, paired, w2sq_assign

GENS = ("affine", "mlp16", "mlp64", "mlp512")
WIDE = ("mlp2048",)                    # follow-up: GPU only (set C7_DEVICE=cuda)
GENS_ALL = GENS + WIDE
DEVICE = os.environ.get("C7_DEVICE", "cpu")
FIELDS = ("double", "none-m", "double-lam")
FIELD_NAME = {"double": "double softmax", "none-m": "curl-free", "double-lam": "double, λ = 0.01"}
SEEDS = (0, 1, 2)
DECAYS = (0.99, 0.999, 0.9999)
LAM = 0.01
N_PROBE = 256
MSD_LAGS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000)   # in snapshots
SKEW_LAGS = (10, 30, 100, 300, 1000)                                           # in snapshots


def out_dir(smoke: bool) -> Path:
    return Path("results/motion_smoke" if smoke else "results/motion")


@dataclass(frozen=True)
class Motion:
    gen: str
    field: str
    seed: int = 0
    iters: int = 100000
    task: str = "mnist"

    def stem(self) -> str:
        return f"motion__{self.task}__{self.gen}__{self.field}__it{self.iters}__s{self.seed}"


def sched(smoke: bool) -> dict:
    """snapshot spacing of the probes, output-EMA update spacing, evaluation spacing (iterations)"""
    return dict(snap=2, out_every=10, eval_every=100) if smoke else dict(snap=10, out_every=100, eval_every=2500)


def configs(task: str, smoke: bool) -> list:
    it = 1200 if smoke else 100000
    return [Motion(g, f, s, it, task) for g in GENS_ALL for f in FIELDS for s in SEEDS]


def make_gen(name: str, d: int) -> torch.nn.Module:
    import curl_toys as ct
    import extensions as ex
    return ct.AffineGen(d) if name == "affine" else ex.mlp(d, int(name[3:]))


def eval_outputs(task, x_eval: torch.Tensor, x_fd: torch.Tensor) -> dict:
    """task.evaluate's fit metrics from given outputs: latent W2 and MMD² on the 2,000 eval points, FD and
    class KL on the 5,000 FD points, and the outputs' RMS spread."""
    import extensions as ex
    out = {"w2": math.sqrt(w2sq_assign(x_eval, task.real_eval)[0]),
           "mmd2": mmd2(x_eval, task.real_eval, sigmas=(0.5 * task.med, task.med, 2 * task.med)),
           "spread": float(x_eval.var(0).sum().sqrt())}
    feats, probs = [], []
    with torch.no_grad():
        for chunk in x_fd.split(1000):
            h, p = task.clf.features(task.decode(chunk))
            feats.append(h)
            probs.append(p)
    h, p = torch.cat(feats).double(), torch.cat(probs).double()
    out["fd"] = ex.frechet(h.mean(0), torch.cov(h.T), task.mu_real, task.cov_real)
    pc = p.mean(0)
    out["class_kl"] = float((pc * (pc / task.p_real).log()).sum())
    return out


def eval_model(task, f) -> dict:
    with torch.no_grad():
        return eval_outputs(task, f(task.eps_eval), f(task.eps_fd))


# ----------------------------------------------------------------- probe-trajectory analysis
def msd_curve(P: np.ndarray, snap: int) -> dict:
    """MSD(lag) of probe outputs P[t, probe, dim], relative to twice the mean total output variance:
    0 = the same map, 1 = maps as unrelated as two independent draws."""
    T = len(P)
    var = float(P.var(1).sum(-1).mean())
    Pt = torch.from_numpy(P).double()
    out = {}
    for L in MSD_LAGS:
        if L <= 0.6 * T:
            out[L * snap] = float(((Pt[L:] - Pt[:-L]) ** 2).sum(-1).mean()) / (2 * var)
    return out


def slope(curve: dict, lo: int, hi: int) -> float:
    ks = [k for k in curve if lo <= k <= hi]
    if len(ks) < 2:
        return float("nan")
    return float(np.polyfit(np.log(ks), np.log([curve[k] for k in ks]), 1)[0])


def lag_cov(Z: torch.Tensor, L: int) -> torch.Tensor:
    """C(L) = E_t,probe [z_t z_{t+L}^T] for centred trajectories Z[t, probe, dim]."""
    return torch.einsum("tpd,tpe->de", Z[:-L], Z[L:]) / ((len(Z) - L) * Z.shape[1])


def top_plane(S: torch.Tensor):
    """Orthonormal (u, v) spanning the top rotation plane of an antisymmetric S, oriented so u'Sv > 0."""
    w, Q = torch.linalg.eigh(-(S @ S))
    u = Q[:, -1]
    v = S @ u
    v = v / v.norm().clamp_min(1e-300)
    if float(u @ S @ v) < 0:
        v = -v
    return u, v


def plane_angle(C: torch.Tensor, u, v) -> float:
    """Mean rotation (rad) over the lag inside the plane (u, v), positive when it turns u toward v: for
    z_{t+L} = R(theta) z_t, C = s R(-theta) in the plane, so the angle is theta."""
    B = torch.stack([u, v], 1)
    M = B.T @ C @ B
    return math.atan2(float(M[0, 1] - M[1, 0]) / 2, float(M[0, 0] + M[1, 1]) / 2)


def skew_analysis(P: np.ndarray, snap: int) -> dict:
    """Per lag: the antisymmetric share ||S||/||C_sym||; the cosine between the two halves' S
    (consistency: about 0 for noise, 1 for a fixed spinning plane); and the cross-validated rotation of the
    top plane: chosen on one half, measured (signed by that half's orientation) on the other, averaged
    both ways and turned into a rate in rad per 1,000 iterations."""
    Z = torch.from_numpy(P).double()
    Z = Z - Z.mean(0)
    half = len(Z) // 2
    H = [Z[:half] - Z[:half].mean(0), Z[half:] - Z[half:].mean(0)]
    var = float(Z.pow(2).sum(-1).mean())
    out = {}
    for L in SKEW_LAGS:
        if L > 0.4 * half:
            continue
        C = lag_cov(Z, L)
        S, Cs = (C - C.T) / 2, (C + C.T) / 2
        Ch = [lag_cov(h, L) for h in H]
        Sh = [(c - c.T) / 2 for c in Ch]
        cons = float((Sh[0] * Sh[1]).sum() / (Sh[0].norm() * Sh[1].norm()).clamp_min(1e-300))
        cv = []
        for a, b in ((0, 1), (1, 0)):
            u, v = top_plane(Sh[a])
            cv.append(plane_angle(Ch[b], u, v))
        u, v = top_plane(S)
        plane_var = float(((Z @ u) ** 2 + (Z @ v) ** 2).mean())
        sv = torch.linalg.svdvals(S)
        out[L * snap] = {"skew_share": float(S.norm() / Cs.norm()), "consistency": cons,
                         "angle_cv": float(np.mean(cv)), "rate_cv": float(np.mean(cv)) / (L * snap) * 1000,
                         "angle_full": abs(plane_angle(C, u, v)), "plane_var_share": plane_var / var,
                         "top_sv_share": float(sv[0] ** 2 + sv[1] ** 2) / float((sv ** 2).sum())}
    return out


def ema_shrink(d: float, omega: float) -> float:
    """Amplitude kept by an EMA of decay d of something turning at omega rad per step (C2)."""
    return (1 - d) / abs(1 - d * complex(math.cos(omega), math.sin(omega)))


# ----------------------------------------------------------------- training
def train(cfg: Motion, smoke: bool) -> tuple[dict, dict]:
    import curl_toys as ct
    import extensions as ex
    from scipy.linalg import logm
    sc = sched(smoke)
    task = ex.MnistTask(cfg.task)
    d = task.d
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    dev = torch.device(DEVICE)
    gen = make_gen(cfg.gen, d).to(dev)
    cpu = (lambda m: m) if dev.type == "cpu" else (lambda m: copy.deepcopy(m).cpu())
    norm = "none-m" if cfg.field == "none-m" else "double"
    lam = LAM if cfg.field == "double-lam" else 0.0
    opt = torch.optim.AdamW(gen.parameters(), lr=1e-3, weight_decay=0.01)
    emas = {dc: copy.deepcopy(gen).requires_grad_(False) for dc in DECAYS}
    probes = torch.randn(N_PROBE, d, generator=torch.Generator().manual_seed(4242)).to(dev)
    ee, ef = task.eps_eval.to(dev), task.eps_fd.to(dev)
    with torch.no_grad():
        out_ema = {dc: [gen(ee).clone(), gen(ef).clone()] for dc in (0.999, 0.9999)}
    start = cfg.iters // 2
    P, Rs, rits, evals, v2, ckpts = [], [], [], [], [], {}
    t_train = 0.0
    for it in range(1, cfg.iters + 1):
        t0 = time.time()
        eps = torch.randn(256, d, generator=g).to(dev)
        y = task.sample(256, g).to(dev)
        x = gen(eps)
        xd = x.detach()
        with torch.no_grad():
            V = compute_V(xd, y, xd, task.taus, norm)
        loss = ((x - (xd + V)) ** 2).sum(-1).mean()
        if lam:
            loss = loss + lam * ((x - eps) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        t_train += time.time() - t0
        with torch.no_grad():
            for dc, m in emas.items():
                for pe, pp in zip(m.parameters(), gen.parameters()):
                    pe.lerp_(pp, 1 - dc)
            if it % sc["out_every"] == 0:
                xe, xf = gen(ee), gen(ef)
                for dc, (oe, of) in out_ema.items():
                    w = 1 - dc ** sc["out_every"]
                    oe.lerp_(xe, w)
                    of.lerp_(xf, w)
            if it > start:
                v2.append(float((V ** 2).sum(-1).mean()))
                if it % sc["snap"] == 0:
                    P.append(gen(probes).cpu().numpy().astype(np.float32))
                if cfg.gen == "affine" and it % (50 * sc["snap"]) == 0:
                    Rs.append(ct._polar(gen.A.cpu()))
                    rits.append(it)
        if it >= start and (it - start) % (cfg.iters // 10) == 0:
            ckpts[it] = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}
        if it >= start and (it - start) % sc["eval_every"] == 0:
            evals.append({"iter": it, "live": eval_model(task, cpu(gen)),
                          **{f"ema{dc}": eval_model(task, cpu(emas[dc])) for dc in (0.999, 0.9999)}})
    P = np.stack(P)
    gen, emas = cpu(gen), {dc: cpu(m) for dc, m in emas.items()}
    out_ema = {dc: [t.cpu() for t in v] for dc, v in out_ema.items()}
    var_live = float(P.var(1).sum(-1).mean())
    final = {"train_seconds": t_train, "v2_late": float(np.mean(v2)), "v2_rel": float(np.mean(v2)) / var_live,
             "var_probe": var_live}
    msd = msd_curve(P, sc["snap"])
    final["msd"] = {str(k): v for k, v in msd.items()}
    s = sc["snap"]
    final["beta_short"] = slope(msd, 1 * s, 10 * s)
    final["beta_mid"] = slope(msd, 10 * s, 100 * s)
    final["beta_long"] = slope(msd, 100 * s, 1000 * s)
    final["skew"] = {str(k): v for k, v in skew_analysis(P, s).items()}
    # the long average against the checkpoints it averages
    live, last = evals[-1]["live"], evals[-1]
    final["live"] = live
    for dc in (0.999, 0.9999):
        final[f"weight_ema{dc}"] = last[f"ema{dc}"]
        with torch.no_grad():
            final[f"output_ema{dc}"] = eval_outputs(task, *out_ema[dc])
        its = np.array([e["iter"] for e in evals], float)
        w = dc ** (its[-1] - its)
        w = w / w.sum()
        final[f"lagmatched{dc}"] = {k: float(sum(wi * e["live"][k] for wi, e in zip(w, evals)))
                                    for k in ("fd", "w2", "mmd2", "class_kl", "spread")}
    for dc, m in emas.items():
        with torch.no_grad():
            final[f"weight_spread{dc}"] = float(m(task.eps_eval).var(0).sum().sqrt()) / live["spread"]
    for dc in (0.999, 0.9999):
        final[f"output_spread{dc}"] = final[f"output_ema{dc}"]["spread"] / live["spread"]
    final["field_rot_share"] = ct.field_rotation_share(task, gen, "double" if norm == "double" else "none",
                                                       10 if smoke else 100, cfg.seed)
    curves = {"evals": [{"iter": e["iter"], **{k: {m: e[k][m] for m in ("fd", "mmd2", "w2", "spread")}
                                               for k in ("live", "ema0.999", "ema0.9999")}} for e in evals]}
    if cfg.gen == "affine":              # C6's direct measure of the input-space rotation, for comparison
        steps = []
        for k in range(len(Rs) - 1):
            st = np.real(logm(Rs[k + 1] @ Rs[k].T))
            steps.append((st - st.T) / 2)
        cum = np.cumsum(steps, 0)
        span = (rits[-1] - rits[0]) / 1000
        final["rot_net_rate"] = float(np.linalg.norm(cum[-1]) / math.sqrt(2) / span)
        final["rot_coherence"] = float(np.linalg.norm(cum[-1]) / sum(np.linalg.norm(st) for st in steps))
        final["rot_plane_angles"] = [round(float(t), 4) for t in
                                     np.sort(np.abs(np.linalg.eigvals(cum[-1]).imag))[::-1][::2][:4]]
    with torch.no_grad():
        z = task.eps_eval[:10]
        imgs = {"live": gen(z), "weight_ema": emas[0.9999](z), "output_ema": out_ema[0.9999][0][:10]}
        samples = {k: (task.decode(v).clamp(0, 1) * 255).round().to(torch.uint8).reshape(10, -1).tolist()
                   for k, v in imgs.items()}
    keep = P[::10, :64]                                       # every 10 snapshots, 64 probes, for re-analysis
    return ({"config": asdict(cfg), "final": final, "curves": curves, "samples": samples},
            {"P": keep.astype(np.float32), "snap": 10 * s}, ckpts)


def run_job(cfg: Motion, smoke: bool) -> str:
    torch.set_num_threads(int(os.environ.get("C7_THREADS", "1")))
    out = out_dir(smoke) / "runs"
    p = out / f"{cfg.stem()}.json"
    if p.exists():
        return f"cached {p.stem}"
    t0 = time.time()
    res, arr, ckpts = train(cfg, smoke)
    res["seconds"] = time.time() - t0
    np.savez_compressed(out / f"{cfg.stem()}.npz", **arr)
    torch.save(ckpts, out / f"{cfg.stem()}.pt")
    p.write_text(json.dumps(res))
    return f"{p.stem:60s} {res['seconds']:.0f}s"


def cmd_run(a):
    out = out_dir(a.smoke)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    order = {"mlp2048": -1, "mlp512": 0, "mlp64": 1, "affine": 2, "mlp16": 3}
    gens = a.gens.split(",") if a.gens else GENS
    fields = a.fields.split(",") if a.fields else FIELDS
    cfgs = sorted([c for c in configs(a.task, a.smoke) if c.gen in gens and c.field in fields],
                  key=lambda c: order[c.gen])
    print(f"{len(cfgs)} runs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, c, a.smoke) for c in cfgs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                import traceback
                msg = f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}"
            print(f"[{i}/{len(cfgs)} {time.time() - t0:.0f}s] {msg}", flush=True)
    report(a.smoke, [a.task])


# ----------------------------------------------------------------- report
def ci(vals) -> tuple[float, float]:
    return paired(list(vals), [0.0] * len(vals))


def fmt(vals, spec=".2f") -> str:
    m, h = ci(vals)
    return f"{m:{spec}} ± {h:{spec}}"


def classify(f: dict, smoke: bool) -> dict:
    """Pre-registered rules (PLAN.md amendment 12), per run."""
    b = f["beta_long"]
    motion = "bounded" if b < 0.4 else "diffusive" if b < 1.4 else "ballistic"
    lag = str(100 * sched(smoke)["snap"])
    sk = f["skew"].get(lag, {})
    return {"motion": motion, "consistency": sk.get("consistency", float("nan")),
            "rate_cv": sk.get("rate_cv", float("nan"))}


def load_runs(task: str, smoke: bool) -> dict:
    R = {}
    for c in configs(task, smoke):
        p = out_dir(smoke) / "runs" / f"{c.stem()}.json"
        if p.exists():
            R.setdefault((c.gen, c.field), []).append(json.loads(p.read_text()))
    return R


def table(task: str, smoke: bool) -> list:
    R = load_runs(task, smoke)
    sc = sched(smoke)
    lag_spin = 100 * sc["snap"]
    lag_dec = 1000 * sc["snap"]
    md = [f"## {task}", "",
          "| generator | field | residual E‖V‖² / var | MSD slope: 10-100 / 100-1k / 1k-10k it. | decorrelation "
          f"r({lag_dec:,}) | spin at {lag_spin:,} it.: consistency; cross-val. rate (rad / 1k it.) | EMA 0.9999 "
          "spread: weights / outputs | FD: live (lag-matched) → weight EMA → output EMA | averaging effect "
          "on FD (weight EMA − lag-matched) | motion; spin; averaging |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = {}
    for gname in GENS_ALL:
        for fld in FIELDS:
            rs = R.get((gname, fld))
            if not rs:
                continue
            fs = [r["final"] for r in rs]
            gk = lambda k: [f[k] for f in fs]
            cl = [classify(f, smoke) for f in fs]
            cons = [c["consistency"] for c in cl]
            rate = [c["rate_cv"] for c in cl]
            dec = [f["msd"].get(str(lag_dec), float("nan")) for f in fs]
            fd_lm = [f["lagmatched0.9999"]["fd"] for f in fs]
            fd_w = [f["weight_ema0.9999"]["fd"] for f in fs]
            fd_o = [f["output_ema0.9999"]["fd"] for f in fs]
            eff = [w - l for w, l in zip(fd_w, fd_lm)]
            motions = [c["motion"] for c in cl]
            motion = max(set(motions), key=motions.count)
            spin = "spin" if min(cons) >= 0.5 and all(r > 0 for r in rate) else "no spin"
            rel = np.mean(eff) / np.mean(fd_lm)
            avg = ("harm" if all(e > 0 for e in eff) and rel > 0.05 else
                   "helps" if all(e < 0 for e in eff) else "neutral")
            verdicts[(gname, fld)] = (motion, spin, avg)
            md.append(f"| {gname} | {FIELD_NAME[fld]} | {np.mean(gk('v2_rel')):.4f} | "
                      f"{np.mean(gk('beta_short')):.2f} / {np.mean(gk('beta_mid')):.2f} / "
                      f"{fmt(gk('beta_long'))} | {np.mean(dec):.3f} | "
                      f"{np.mean(cons):+.2f} (min {min(cons):+.2f}); {fmt(rate, '+.3f')} | "
                      f"{np.mean(gk('weight_spread0.9999')):.3f} / {np.mean(gk('output_spread0.9999')):.3f} | "
                      f"{np.mean(fd_lm):.1f} → {np.mean(fd_w):.1f} → {np.mean(fd_o):.1f} | "
                      f"{fmt(eff, '+.1f')} ({100 * rel:+.0f}%) | {motion}; {spin}; {avg} |")
    md += ["", "Secondary (means over seeds): MMD² and latent W2 of live (lag-matched) → weight EMA → output EMA "
           "at decay 0.9999; field rotation share; for the affine generator, C6's input-space rotation.", "",
           "| generator | field | MMD² ×1e3 | latent W2 | class KL | field rotation share | affine: net rate; "
           "coherence |", "|---|---|---|---|---|---|---|"]
    for gname in GENS_ALL:
        for fld in FIELDS:
            rs = R.get((gname, fld))
            if not rs:
                continue
            fs = [r["final"] for r in rs]
            tri = lambda m, s=1.0, sp=".2f": " → ".join(
                f"{np.mean([f[k][m] for f in fs]) * s:{sp}}"
                for k in ("lagmatched0.9999", "weight_ema0.9999", "output_ema0.9999"))
            aff = (f"{np.mean([f['rot_net_rate'] for f in fs]):.3f}; {np.mean([f['rot_coherence'] for f in fs]):.2f}"
                   if gname == "affine" else "—")
            md.append(f"| {gname} | {FIELD_NAME[fld]} | {tri('mmd2', 1e3)} | {tri('w2')} | {tri('class_kl', 1, '.3f')} | "
                      f"{np.mean([f['field_rot_share'] for f in fs]):.3f} | {aff} |")
    return md, verdicts


def weight_table(task: str, smoke: bool) -> list:
    """How far the weights move between late checkpoints, relative to their norm, next to how far the map
    moves (decorrelation from the connectivity runs)."""
    import extensions as ex
    md = [f"### {task}: weight travel, map travel and nonlinearity between late checkpoints", "",
          "Cells: relative weight distance ‖θ_b − θ_a‖ / ‖θ_a‖; decorrelation r of the two maps; nonlinearity "
          "κ = E‖f(θ_mid)(ε) − ½(f_a + f_b)(ε)‖² / E‖½(f_a − f_b)(ε)‖² (0 for a generator linear in its weights, "
          "where the weight average is the output average). Means over pairs at that lag and seeds.", ""]
    rows = []
    task_obj = None
    for gname in GENS_ALL:
        for fld in FIELDS:
            per_lag = {}
            for c in configs(task, smoke):
                if (c.gen, c.field) != (gname, fld):
                    continue
                pt = out_dir(smoke) / "runs" / f"{c.stem()}.pt"
                cj = out_dir(smoke) / "runs" / f"connect__{c.stem()}.json"
                if not (pt.exists() and cj.exists()):
                    continue
                if task_obj is None:
                    task_obj = ex.MnistTask(task)
                ck = torch.load(pt)
                gen = make_gen(c.gen, task_obj.d).requires_grad_(False)

                def out(sd):
                    gen.load_state_dict(sd)
                    with torch.no_grad():
                        return gen(task_obj.eps_eval).double()
                vec = {it: torch.cat([v.flatten().double() for v in sd.values()]) for it, sd in ck.items()}
                fo = {it: out(sd) for it, sd in ck.items()}
                for q in json.loads(cj.read_text())["pairs"]:
                    a, b = q["a"], q["b"]
                    wd = float((vec[b] - vec[a]).norm() / vec[a].norm())
                    fm = out({k: (ck[a][k] + ck[b][k]) / 2 for k in ck[a]})
                    half = (fo[a] - fo[b]) / 2
                    kap = float(((fm - (fo[a] + fo[b]) / 2) ** 2).sum(1).mean() / (half ** 2).sum(1).mean().clamp_min(1e-30))
                    per_lag.setdefault(q["lag"], []).append((wd, q["decorrelation"], kap))
            if per_lag:
                rows.append((gname, fld, per_lag))
    if not rows:
        return []
    lags = sorted(rows[0][2])
    pick = (lags[0], lags[len(lags) // 2], lags[-1])
    md += ["| generator | field | " + " | ".join(f"lag {l:,}" for l in pick) + " |", "|---|---|" + "---|" * len(pick)]
    for gname, fld, pl in rows:
        md.append(f"| {gname} | {FIELD_NAME[fld]} | " + " | ".join(
            f"{np.mean([w for w, _, _ in pl[l]]):.4f}; {np.mean([r for _, r, _ in pl[l]]):.2f}; "
            f"{np.mean([k for _, _, k in pl[l]]):.2f}" for l in pick) + " |")
    return md + [""]


def report(smoke: bool, tasks=("mnist", "fmnist")):
    out = out_dir(smoke)
    tasks = [t for t in tasks if load_runs(t, smoke)]
    md = ["# C7: late map motion, hidden spin and the long weight average on 16-d image latents", "",
          "Exploratory (PLAN.md amendment 12). Script: `map_motion.py`. Seeds 0-2; ± is a 95% t interval over seeds. "
          "Late window: the second half of training. 256 fixed probe noise vectors, snapshotted every "
          f"{sched(smoke)['snap']} iterations.", "",
          "- Residual: the late mean E‖V‖² over the probes' total output variance (how far from fitted).",
          "- MSD slope: of log MSD(lag) against log lag; 0 = jitter around a fixed map (plateau), 1 = diffusion, "
          "2 = steady drift or rotation.",
          "- Decorrelation r(lag) = MSD(lag) / (2 × output variance): 0 = the same map, 1 = as unrelated as two "
          "independent maps.",
          "- Spin: antisymmetric part S of the probes' lag covariance. Consistency is the cosine between the two "
          "window halves' S (about 0 for noise, 1 for one plane spinning steadily). The cross-validated rate is "
          "the rotation of the top plane of one half's S, measured on the other half (0 on average for noise).",
          "- EMA spread: √tr Cov of the averaged generator's outputs over the live one's. Output EMA: the same "
          "decay applied to the outputs of fixed noise, which is what a weight average does to a linear generator.",
          "- Lag-matched: the live checkpoints' FD weighted by the EMA's own weights (evaluations every "
          f"{sched(smoke)['eval_every']:,} iterations), i.e. the mean quality of what the average is made of.", ""]
    allv = {}
    for t in tasks:
        m, v = table(t, smoke)
        md += m + [""] + connect_table(t, smoke) + longavg_table(t, smoke) + weight_table(t, smoke)
        allv[t] = v
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    figure(out, tasks, smoke)
    return allv


def figure(out: Path, tasks, smoke: bool):
    """Three rows per task (columns): how far the MLP-512 map moves; whether any plane spins (per seed);
    what long-window weight averages cost."""
    plt = de._plt()
    colors = {"double": de.SERIES[0], "none-m": de.SERIES[1], "double-lam": de.SERIES[2]}
    lag_spin = str(100 * sched(smoke)["snap"])
    fig, axes = plt.subplots(4, len(tasks), figsize=(6.4 * len(tasks), 16.5), squeeze=False)
    for ti, t in enumerate(tasks):
        R = load_runs(t, smoke)
        ax = axes[0, ti]
        for fld in FIELDS:
            rs = R.get(("mlp512", fld))
            if not rs:
                continue
            ks = sorted(int(k) for k in rs[0]["final"]["msd"])
            ys = np.array([[r["final"]["msd"][str(k)] for k in ks] for r in rs]).mean(0)
            ax.plot(ks, ys, "o-", color=colors[fld], lw=2, ms=4, label=FIELD_NAME[fld])
        ax.axvline(10000, color=de.GRAY, lw=1, ls=":")
        ax.text(11000, 0.004, "horizon of an\nEMA with decay 0.9999", fontsize=7.5, color=de.INK2, va="bottom")
        ax.set(xscale="log", yscale="log", title=f"{t}: how far the MLP-512 map moves",
               xlabel="lag (iterations)", ylabel="decorrelation  r = MSD / (2 × output variance)")
        ax.legend(fontsize=8, loc="upper left")
        ax = axes[1, ti]
        gens = [g for g in GENS_ALL if any((g, f) in R for f in FIELDS)]
        for gi, gname in enumerate(gens):
            for fi, fld in enumerate(FIELDS):
                rs = R.get((gname, fld))
                if not rs:
                    continue
                vals = [r["final"]["skew"][lag_spin]["consistency"] for r in rs]
                x = gi + (fi - 1) * 0.24
                ax.scatter([x] * len(vals), vals, s=26, color=colors[fld], edgecolor="white", linewidth=0.8,
                           zorder=3, label=FIELD_NAME[fld] if gi == 0 else None)
                ax.hlines(np.mean(vals), x - 0.09, x + 0.09, color=colors[fld], lw=2, zorder=2)
        ax.axhline(0.5, color=de.GRAY, lw=1, ls=(0, (4, 3)))
        ax.axhline(0, color=de.GRAY, lw=0.8)
        ax.text(len(gens) - 0.55, 0.52, "spin threshold", fontsize=7.5, color=de.INK2, ha="right", va="bottom")
        ax.set_xticks(range(len(gens)), [g.replace("mlp", "MLP-") for g in gens])
        ax.set(ylim=(-0.7, 1.08), title=f"{t}: does a plane spin? (dot = seed, bar = mean)",
               ylabel=f"consistency of the rotation, lag {int(lag_spin):,}")
        ax.legend(fontsize=8, loc="lower left")
        ax = axes[2, ti]
        for fld in FIELDS:
            rs = []
            for c in configs(t, smoke):
                if (c.gen, c.field) == ("mlp512", fld):
                    pth = out / "runs" / f"longavg__{c.stem()}.json"
                    if pth.exists():
                        rs.append(json.loads(pth.read_text()))
            if not rs:
                continue
            wins = sorted(rs[0]["windows"], key=int)
            rel = np.array([[100 * (r["windows"][w]["weight_avg"]["fd"] / r["windows"][w]["ckpts"]["fd"] - 1)
                             for w in wins] for r in rs])
            xs = [int(w) for w in wins]
            ax.plot(xs, rel.mean(0), "o-", color=colors[fld], lw=2, ms=5, label=FIELD_NAME[fld])
            ax.vlines(xs, rel.min(0), rel.max(0), color=colors[fld], lw=1, alpha=0.6)
        ax.axhline(0, color=de.GRAY, lw=0.8)
        ax.set_xticks([10000, 20000, 50000], ["10,000", "20,000", "50,000"])
        ax.set(title=f"{t}: MLP-512, uniform weight average of late checkpoints",
               xlabel="averaging window (iterations); vertical lines: seed range",
               ylabel="FD of the average vs its checkpoints (%; > 0 is worse)")
        ax.legend(fontsize=8, loc="upper left")
        ax = axes[3, ti]
        gens = [g for g in GENS_ALL if any((g, f) in R for f in FIELDS)]
        seen = set()
        for gi, gname in enumerate(gens):
            for fi, fld in enumerate(FIELDS):
                rs = R.get((gname, fld))
                if not rs or (fld == "none-m" and gname in ("mlp16", "mlp64")):       # curl-free fit fails there
                    continue
                vals = [100 * (r["final"]["weight_ema0.9999"]["fd"] / r["final"]["lagmatched0.9999"]["fd"] - 1)
                        for r in rs]
                x = gi + (fi - 1) * 0.24
                ax.scatter([x] * len(vals), vals, s=26, color=colors[fld], edgecolor="white", linewidth=0.8,
                           zorder=3, label=None if fld in seen else FIELD_NAME[fld])
                seen.add(fld)
                ax.hlines(np.mean(vals), x - 0.09, x + 0.09, color=colors[fld], lw=2, zorder=2)
        ax.axhline(0, color=de.GRAY, lw=0.8)
        ax.set_xticks(range(len(gens)), [g.replace("mlp", "MLP-") for g in gens])
        ax.set(title=f"{t}: EMA 0.9999 of the weights vs the checkpoints it averages",
               ylabel="FD change (%; > 0 is worse)",
               xlabel="dot = seed, bar = mean; curl-free omitted at widths 16 and 64, where it does not fit")
        ax.legend(fontsize=8, loc="best")
    for a_ in axes.flat:
        de._grid(a_)
    fig.tight_layout()
    fig.savefig(out / "motion.png", dpi=140)
    plt.close(fig)
    # samples: live vs weight EMA vs output EMA, seed 0, double field, per generator
    fig, axes = plt.subplots(len(tasks), 1, figsize=(10, 6.2 * len(tasks)), squeeze=False)
    for ti, t in enumerate(tasks):
        R = load_runs(t, smoke)
        rows = []
        for gname in GENS_ALL:
            rs = R.get((gname, "double"))
            if not rs:
                continue
            smp = rs[0]["samples"]
            for k, lab in (("live", "model"), ("weight_ema", "weight EMA 0.9999"), ("output_ema", "output EMA 0.9999")):
                rows.append((f"{gname}: {lab}", np.concatenate(
                    [np.asarray(im, dtype=np.uint8).reshape(28, 28) for im in smp[k]], 1)))
        ax = axes[ti, 0]
        ax.imshow(255 - np.concatenate([r[1] for r in rows], 0), cmap="gray", vmin=0, vmax=255)
        ax.set_yticks([14 + 28 * i for i in range(len(rows))], [r[0] for r in rows], fontsize=8)
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{t}: the same 10 noise vectors at the end (seed 0, double softmax)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "motion_samples.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out / 'summary.md'}, {out / 'motion.png'}, {out / 'motion_samples.png'}")


# ----------------------------------------------------------------- weight midpoints vs output midpoints
def connect_job(cfg: Motion, smoke: bool) -> str:
    """For every pair of late checkpoints (every 10% of training in the second half): how unrelated their
    maps are (decorrelation r), and the fit of their weight midpoint against their output midpoint and their
    own mean fit. For a linear generator the two midpoints coincide. A weight midpoint much worse than its
    endpoints is a barrier (no linear mode connectivity); an output midpoint is a blend of two maps."""
    import extensions as ex
    torch.set_num_threads(1)
    t0 = time.time()
    p = out_dir(smoke) / "runs" / f"connect__{cfg.stem()}.json"
    if p.exists():
        return f"cached {p.stem}"
    task = ex.MnistTask(cfg.task)
    ck = torch.load(out_dir(smoke) / "runs" / f"{cfg.stem()}.pt")
    its = sorted(ck)
    gen = make_gen(cfg.gen, task.d)

    def model(sd):
        m = copy.deepcopy(gen)
        m.load_state_dict(sd)
        return m.requires_grad_(False)

    with torch.no_grad():
        outs = {it: (model(ck[it])(task.eps_eval), model(ck[it])(task.eps_fd)) for it in its}
    ends = {it: eval_outputs(task, *outs[it]) for it in its}
    pairs = []
    for i, a in enumerate(its):
        for b in its[i + 1:]:
            (ea, fa), (eb, fb) = outs[a], outs[b]
            var = 0.5 * float(ea.var(0).sum() + eb.var(0).sum())
            r = float(((ea - eb) ** 2).sum(-1).mean()) / (2 * var)
            wm = eval_model(task, model({k: (ck[a][k] + ck[b][k]) / 2 for k in ck[a]}))
            om = eval_outputs(task, (ea + eb) / 2, (fa + fb) / 2)
            endm = {k: 0.5 * (ends[a][k] + ends[b][k]) for k in ("fd", "w2", "mmd2", "class_kl", "spread")}
            pairs.append({"a": a, "b": b, "lag": b - a, "decorrelation": r, "ends": endm,
                          "weight_mid": wm, "output_mid": om})
    res = {"config": asdict(cfg), "pairs": pairs, "seconds": time.time() - t0}
    p.write_text(json.dumps(res))
    return f"{p.stem:70s} {res['seconds']:.0f}s"


def cmd_connect(a):
    cfgs = [c for c in configs(a.task, a.smoke) if (out_dir(a.smoke) / "runs" / f"{c.stem()}.pt").exists()]
    print(f"{len(cfgs)} connectivity jobs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(connect_job, c, a.smoke) for c in cfgs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                import traceback
                msg = f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}"
            print(f"[{i}/{len(cfgs)} {time.time() - t0:.0f}s] {msg}", flush=True)


def connect_table(task: str, smoke: bool) -> list:
    rows = []
    for gname in GENS_ALL:
        for fld in FIELDS:
            rs = []
            for c in configs(task, smoke):
                if (c.gen, c.field) == (gname, fld):
                    p = out_dir(smoke) / "runs" / f"connect__{c.stem()}.json"
                    if p.exists():
                        rs.append(json.loads(p.read_text()))
            if not rs:
                continue
            lags = sorted({q["lag"] for q in rs[0]["pairs"]})
            cells = []
            for lag in (lags[0], lags[len(lags) // 2], lags[-1]):
                qs = [q for r in rs for q in r["pairs"] if q["lag"] == lag]
                m = lambda f: float(np.mean([f(q) for q in qs]))
                cells.append(f"{m(lambda q: q['decorrelation']):.2f}; "
                             f"{m(lambda q: q['ends']['fd']):.1f} / {m(lambda q: q['weight_mid']['fd']):.1f} / "
                             f"{m(lambda q: q['output_mid']['fd']):.1f}; "
                             f"{m(lambda q: q['weight_mid']['spread'] / q['ends']['spread']):.2f} / "
                             f"{m(lambda q: q['output_mid']['spread'] / q['ends']['spread']):.2f}")
            rows.append((gname, fld, lags, cells))
    if not rows:
        return []
    lags = rows[0][2]
    pick = (lags[0], lags[len(lags) // 2], lags[-1])
    md = [f"### {task}: weight midpoint vs output midpoint of two late checkpoints", "",
          "Each cell: decorrelation r of the two maps; FD of the endpoints (mean) / weight midpoint / output "
          "midpoint; spread of the weight midpoint / output midpoint over the endpoints'. Means over all pairs "
          "at that lag and over seeds.", "",
          "| generator | field | " + " | ".join(f"lag {l:,}" for l in pick) + " |",
          "|---|---|" + "---|" * len(pick)]
    for gname, fld, _, cells in rows:
        md.append(f"| {gname} | {FIELD_NAME[fld]} | " + " | ".join(cells) + " |")
    return md + [""]


# ----------------------------------------------------------------- geometry of the curl: 2-D vs 16-D
def skew_stats(Ss: torch.Tensor, Js: torch.Tensor) -> dict:
    """Ss: local skew parts (n, d, d) of the field's Jacobian; Js: the full Jacobians.
    - rot_share: mean ||skew|| / ||sym|| (C6's field rotation share, per point);
    - top_plane: share of ||skew||^2 in its strongest plane, per point (1 in 2-D);
    - planes_eff: effective number of planes per point, (sum s_k^2)^2 / sum s_k^4 over plane strengths;
    - align: mean |cosine| between two points' skew matrices (do they turn in the same plane?);
    - signed: mean cosine (same plane and same sense?);
    - coherence: ||mean skew|| / mean ||skew||, how much of the local curl survives averaging over points."""
    n, d = Ss.shape[0], Ss.shape[1]
    sym = (Js + Js.transpose(1, 2)) / 2
    nrm = Ss.flatten(1).norm(dim=1)
    sv = torch.linalg.svdvals(Ss)[:, ::2]                     # one value per plane
    e = sv ** 2
    U = Ss.flatten(1) / nrm[:, None].clamp_min(1e-300)
    G = U @ U.T
    off = ~torch.eye(n, dtype=torch.bool)
    return {"d": d, "n": n, "rot_share": float((nrm / sym.flatten(1).norm(dim=1)).mean()),
            "top_plane": float((e[:, 0] / e.sum(1)).mean()),
            "planes_eff": float((e.sum(1) ** 2 / (e ** 2).sum(1)).mean()),
            "align": float(G[off].abs().mean()), "signed": float(G[off].mean()),
            "coherence": float(Ss.mean(0).norm() / nrm.mean()), "noise_floor": 1 / math.sqrt(n)}


def field_jacobians(q: torch.Tensor, x: torch.Tensor, y: torch.Tensor, taus, norm="double"):
    jac = torch.autograd.functional.jacobian
    x, y = x.double(), y.double()
    Js = torch.stack([jac(lambda qq: de.field_at(qq[None], x, y, taus, norm)[0], qi) for qi in q.double()])
    return (Js - Js.transpose(1, 2)) / 2, Js


def cmd_fieldgeom(a):
    """Where the curl lives. For softmax weights, grad log W_j = a_j u_j + b (u_j the unit vector from q to
    point j, b shared by one side), so the skew part of the Jacobian at q is a sum of wedges V_side ^ b_side:
    a rotation in a few planes, which change from point to point. In 2-D every plane is the same plane, so the
    local curls can only cancel by sign; in 16-D they can also cancel by orientation. This measures both, on
    the 2-D sets and the 16-D latents, for an isotropic Gaussian matched to the data (C1's q), for the data
    blurred by noise, and for trained C7 generators."""
    import extensions as ex
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(11)
    nb, nq = 1024, a.points
    rows = []

    def gauss_like(y, n):
        m = y.mean(0)
        s = float((y - m).pow(2).sum(1).mean() / y.shape[1]) ** 0.5
        return m + s * torch.randn(n, y.shape[1], generator=g, dtype=y.dtype)

    def blur(y, n, sd):
        return y[torch.randint(0, len(y), (n,), generator=g)] + sd * torch.randn(n, y.shape[1], generator=g)

    def add(name, gen_name, x, q, y, taus):
        for norm in ("double", "row"):
            S, J = field_jacobians(q, x, y, taus, norm)
            rows.append({"data": name, "generated": gen_name, "norm": norm, **skew_stats(S, J)})
            print(json.dumps(rows[-1]), flush=True)

    for ds in ("pinwheel", "pinwheel-mirror", "ring", "swissroll"):
        y = de.sample_data(ds, nb, g)
        med = float(torch.cdist(y[:500], y[:500]).median())
        add(ds, "matched Gaussian", gauss_like(y, nb), gauss_like(y, nq), y, de.TAUS)
        add(ds, "blurred data", blur(y, nb, 0.1 * med), blur(y, nq, 0.1 * med), y, de.TAUS)
    for task_name in ("mnist", "fmnist"):
        task = ex.MnistTask(task_name)
        y = task.sample(nb, g)
        add(task_name, "matched Gaussian", gauss_like(y, nb), gauss_like(y, nq), y, task.taus)
        add(task_name, "blurred data", blur(y, nb, 0.1 * task.med), blur(y, nq, 0.1 * task.med), y, task.taus)
        for gname in ("mlp512", "mlp16", "affine"):
            cfg = Motion(gname, "double", 0, 100000, task_name)
            p = out_dir(False) / "runs" / f"{cfg.stem()}.pt"
            if not p.exists():
                continue
            ck = torch.load(p)
            gen = make_gen(gname, task.d)
            gen.load_state_dict(ck[max(ck)])
            with torch.no_grad():
                x, q = gen(torch.randn(nb, task.d, generator=g)), gen(torch.randn(nq, task.d, generator=g))
            add(task_name, f"C7 {gname}, trained", x, q, y, task.taus)
    for d in (2, 16):                          # baseline: one plane per point, random orientation and sense
        U, Vv = torch.randn(nq, d, generator=g, dtype=torch.float64), torch.randn(nq, d, generator=g, dtype=torch.float64)
        S = U[:, :, None] * Vv[:, None, :]
        S = S - S.transpose(1, 2)
        rows.append({"data": "random planes", "generated": "—", "norm": "—", **skew_stats(S, S + 3 * torch.eye(d))})
    out = out_dir(False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fieldgeom.json").write_text(json.dumps(rows, indent=1))
    md = ["## Where the curl lives: 2-D sets vs 16-D latents", "",
          f"{nq} query points from the generated distribution; frozen batches of {nb} generated and {nb} data "
          "points. Per point: rotation share ||skew J|| / ||sym J||, the share of the curl in its strongest plane, "
          "and the effective number of planes. Across points: alignment (mean |cos| between two points' skew "
          "matrices), signed agreement (mean cos), and coherence ||mean skew|| / mean ||skew||. Noise floor for "
          f"coherence about {1 / math.sqrt(nq):.2f}.", "",
          "| data | generated | field | d | rotation share | top plane | planes (eff.) | alignment | signed | "
          "coherence |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['data']} | {r['generated']} | {r['norm']} | {r['d']} | {r['rot_share']:.3f} | "
                  f"{r['top_plane']:.2f} | {r['planes_eff']:.2f} | {r['align']:.3f} | {r['signed']:+.3f} | "
                  f"{r['coherence']:.3f} |")
    (out / "fieldgeom.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cmd_torque(a):
    """C1 in d dimensions. q is an isotropic Gaussian matched to the data's mean and variance, so turning it in
    any plane leaves it unchanged: each of the d(d-1)/2 planes is a free direction. The push of V on the plane
    with generator Omega = u v' - v u' is E[V . Omega (x - m)], as a correlation (C1's measure in 2-D). The
    strongest plane is chosen on half the batches and its push measured on the other half (oriented by the
    first), so noise averages to 0. 2-D: the one plane, signed as in C1 (counter-clockwise positive)."""
    import extensions as ex
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(12)
    sets = [(ds, None) for ds in ("pinwheel", "pinwheel-mirror", "ring", "swissroll")] + [(t, t) for t in ("mnist", "fmnist")]
    rows = []
    for name, task_name in sets:
        if task_name:
            task = ex.MnistTask(task_name)
            sample, taus = (lambda n: task.sample(n, g)), task.taus
        else:
            sample, taus = (lambda n, ds=name: de.sample_data(ds, n, g)), de.TAUS
        y_all = sample(20000).double()
        m = y_all.mean(0)
        d = y_all.shape[1]
        sd = float((y_all - m).pow(2).sum(1).mean() / d) ** 0.5
        for norm in ("double", "none"):
            As, Vs, Zs = [], [], []
            for b in range(a.batches):
                x = m + sd * torch.randn(256, d, generator=g, dtype=torch.float64)
                y = sample(256).double()
                V = compute_V(x, y, x, taus, norm)
                z = x - m
                As.append((V.T @ z / 256 - z.T @ V / 256) / 2)
                Vs.append(float(V.pow(2).sum(1).mean()))
                Zs.append(float(z.pow(2).sum(1).mean()))
            As = torch.stack(As)
            rmsV = math.sqrt(np.mean(Vs))
            rmsZ_plane = math.sqrt(np.mean(Zs) * 2 / d)          # RMS |Omega z| for a unit plane
            halves = (As[0::2], As[1::2])
            cv, se = [], []
            for h1, h2 in ((0, 1), (1, 0)):
                u, v = top_plane(halves[h1].mean(0))
                t = torch.stack([2 * (u @ A @ v) for A in halves[h2]])   # E[V . Omega z] per batch
                cv.append(float(t.mean()) / (rmsV * rmsZ_plane))
                se.append(float(t.std() / math.sqrt(len(t))) / (rmsV * rmsZ_plane))
            full = As.mean(0)
            sv = torch.linalg.svdvals(full)[::2]
            row = {"data": name, "d": d, "norm": norm, "push_cv": float(np.mean(cv)), "push_cv_se": float(np.mean(se)),
                   "top_plane_share": float(sv[0] ** 2 / (sv ** 2).sum()),
                   "all_planes": float(2 * full.norm() / math.sqrt(2)) / (rmsV * rmsZ_plane)}
            if d == 2:                                   # C1's signed measure: Omega = R90
                t = torch.stack([2 * A[1, 0] for A in As])
                row["push_signed_2d"] = float(t.mean()) / (rmsV * rmsZ_plane)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = out_dir(False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "torque.json").write_text(json.dumps(rows, indent=1))
    md = ["## The global push on a free rotation plane: 2-D vs 16-D (C1 generalized)", "",
          f"q: isotropic Gaussian matched to the data; {a.batches} batches of 256. Push = E[V · Ω(x − m)] / (RMS V × "
          "RMS Ω(x − m)), in %, for the strongest plane chosen on half the batches and measured on the other "
          "(± one standard error). 2-D also gives C1's signed value (counter-clockwise positive). Top-plane share: "
          "the strongest plane's share of the mean push matrix (1 in 2-D).", "",
          "| data | d | field | push, best plane (cross-validated, %) | 2-D signed (%) | top-plane share |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['data']} | {r['d']} | {r['norm']} | {100 * r['push_cv']:+.2f} ± {100 * r['push_cv_se']:.2f} | "
                  f"{100 * r['push_signed_2d']:+.2f} | " if r["d"] == 2 else
                  f"| {r['data']} | {r['d']} | {r['norm']} | {100 * r['push_cv']:+.2f} ± {100 * r['push_cv_se']:.2f} | — | ")
        md[-1] += f"{r['top_plane_share']:.2f} |"
    (out / "torque.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ----------------------------------------------------------------- long-window weight averages (SWA-like)
LONG_WINDOWS = (2, 3, 6)          # the last k saved checkpoints: windows of 10k, 20k and 50k iterations


def longavg_job(cfg: Motion, smoke: bool) -> str:
    """Uniform weight average and uniform output average of the last k late checkpoints (spaced iters/10),
    against the checkpoints' mean fit. A long-window version of the EMA comparison, and a direct test of
    whether averaging weights across maps that have drifted apart degrades the model."""
    import extensions as ex
    torch.set_num_threads(1)
    t0 = time.time()
    p = out_dir(smoke) / "runs" / f"longavg__{cfg.stem()}.json"
    if p.exists():
        return f"cached {p.stem}"
    task = ex.MnistTask(cfg.task)
    ck = torch.load(out_dir(smoke) / "runs" / f"{cfg.stem()}.pt")
    its = sorted(ck)
    gen = make_gen(cfg.gen, task.d).requires_grad_(False)

    def outs(sd):
        gen.load_state_dict(sd)
        with torch.no_grad():
            return gen(task.eps_eval), gen(task.eps_fd)
    O = {it: outs(ck[it]) for it in its}
    E = {it: eval_outputs(task, *O[it]) for it in its}
    res = {"config": asdict(cfg), "windows": {}}
    for k in LONG_WINDOWS:
        sel = its[-k:]
        wavg = {n: sum(ck[it][n] for it in sel) / k for n in ck[sel[0]]}
        ew = eval_outputs(task, *outs(wavg))
        eo = eval_outputs(task, sum(O[it][0] for it in sel) / k, sum(O[it][1] for it in sel) / k)
        mean = {m: float(np.mean([E[it][m] for it in sel])) for m in ("fd", "w2", "mmd2", "class_kl", "spread")}
        res["windows"][str(sel[-1] - sel[0])] = {"ckpts": mean, "weight_avg": ew, "output_avg": eo}
    res["seconds"] = time.time() - t0
    p.write_text(json.dumps(res))
    return f"{p.stem:70s} {res['seconds']:.0f}s"


def cmd_longavg(a):
    tasks = a.task.split(",")
    cfgs = [c for t in tasks for c in configs(t, a.smoke) if (out_dir(a.smoke) / "runs" / f"{c.stem()}.pt").exists()]
    print(f"{len(cfgs)} long-average jobs on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(longavg_job, c, a.smoke) for c in cfgs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as e:
                import traceback
                msg = f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}"
            print(f"[{i}/{len(cfgs)} {time.time() - t0:.0f}s] {msg}", flush=True)


def longavg_table(task: str, smoke: bool) -> list:
    rows = []
    for gname in GENS_ALL:
        for fld in FIELDS:
            rs = []
            for c in configs(task, smoke):
                if (c.gen, c.field) == (gname, fld):
                    p = out_dir(smoke) / "runs" / f"longavg__{c.stem()}.json"
                    if p.exists():
                        rs.append(json.loads(p.read_text()))
            if rs:
                rows.append((gname, fld, rs))
    if not rows:
        return []
    wins = sorted(rows[0][2][0]["windows"], key=int)
    md = [f"### {task}: uniform averages of the late checkpoints over longer windows", "",
          "Each cell: FD of the checkpoints (mean) / their uniform weight average / their uniform output average; "
          "in brackets, the weight average's FD change over the checkpoints' mean (seed range). Means over seeds.", "",
          "| generator | field | " + " | ".join(f"window {int(w):,}" for w in wins) + " |", "|---|---|" + "---|" * len(wins)]
    for gname, fld, rs in rows:
        cells = []
        for w in wins:
            c = [r["windows"][w]["ckpts"]["fd"] for r in rs]
            wa = [r["windows"][w]["weight_avg"]["fd"] for r in rs]
            oa = [r["windows"][w]["output_avg"]["fd"] for r in rs]
            rel = [100 * (b / a - 1) for a, b in zip(c, wa)]
            cells.append(f"{np.mean(c):.1f} / {np.mean(wa):.1f} / {np.mean(oa):.1f} ({min(rel):+.0f} to {max(rel):+.0f}%)")
        md.append(f"| {gname} | {FIELD_NAME[fld]} | " + " | ".join(cells) + " |")
    return md + [""]


# ----------------------------------------------------------------- feature-space drifting
def cmd_pullback(a):
    """At scale the drift is computed on features y = phi(x) and reaches x as G(x) = J_phi(x)^T V(phi(x)).
    Then dG = Hessian terms (symmetric) + J_phi^T J_V J_phi, so skew(dG) = J_phi^T skew(J_V) J_phi exactly:
    an encoder can reshape the curl (concentrate it on the directions it is sensitive to) but cannot create
    it, and a curl-free feature field stays curl-free in x. Checked numerically on a random smooth encoder
    R^64 -> R^16, with the double-softmax and the unnormalized field."""
    torch.manual_seed(0)
    Dx, d = 64, 16
    phi = torch.nn.Sequential(torch.nn.Linear(Dx, 128), torch.nn.Tanh(), torch.nn.Linear(128, 128),
                              torch.nn.Tanh(), torch.nn.Linear(128, d)).double()
    for p in phi.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(1)
    xb = torch.randn(256, Dx, generator=g, dtype=torch.float64)
    feats = phi(xb)
    ys = feats[torch.randperm(256, generator=g)] @ torch.linalg.qr(torch.randn(d, d, generator=g,
                                                                                dtype=torch.float64))[0] * 1.2 + 0.3
    med = float(torch.cdist(ys, ys).median())
    taus = tuple(t * med for t in (0.02, 0.04, 0.08))
    jac = torch.autograd.functional.jacobian
    res = {}
    for norm in ("double", "none"):
        errs, sh_y, sh_x, conc = [], [], [], []
        for i in range(a.points):
            q = xb[i].clone()
            V = lambda yy: de.field_at(yy[None], feats, ys, taus, norm)[0]
            G = lambda qq: jac(phi, qq, create_graph=True).T @ V(phi(qq))
            JG = jac(G, q)
            Jp = jac(phi, q)
            JV = jac(V, phi(q))
            skx, sky = (JG - JG.T) / 2, (JV - JV.T) / 2
            pred = Jp.T @ sky @ Jp
            scale = max(float(skx.norm()), 1e-300)
            errs.append(float((skx - pred).norm()) / scale)
            sh_y.append(float(sky.norm() / ((JV + JV.T) / 2).norm()))
            sh_x.append(float(skx.norm() / ((JG + JG.T) / 2).norm()))
            sv = torch.linalg.svdvals(skx)
            conc.append(float((sv[:4] ** 2).sum() / (sv ** 2).sum()))
        res[norm] = {"rel_err_identity": float(np.max(errs)), "rot_share_features": float(np.mean(sh_y)),
                     "rot_share_x": float(np.mean(sh_x)),
                     "top2planes_energy_share_x": float(np.mean(conc))}
    out = Path("results/motion")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pullback.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------- overview figure (for a README)
def cmd_overview(a):
    """Three figures from the finished runs: overview.png (what moves, and what long weight averages cost),
    mnist_vs_fmnist.png (width 512: wander, rotate, cost per data set) and overview_samples.png (the same noise
    through the model, its weight average and its output average)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator
    plt = de._plt()
    out = out_dir(False)
    colors = {"double": de.SERIES[0], "none-m": de.SERIES[1], "double-lam": de.SERIES[2]}
    legend_name = {"double": "double softmax (has curl)", "none-m": "curl-free field",
                   "double-lam": "double softmax + λ = 0.01"}
    R = {t: load_runs(t, False) for t in ("mnist", "fmnist")}

    def longavg(t, g, f):
        rs = []
        for s in SEEDS:
            p = out / "runs" / f"longavg__{Motion(g, f, s, 100000, t).stem()}.json"
            if p.exists():
                rs.append(json.loads(p.read_text()))
        return rs

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))
    # a, b: decorrelation against lag, MLP-512
    for ax, t, title in ((axes[0, 0], "mnist", "a.  MNIST, width 512: the map wanders"),
                         (axes[0, 1], "fmnist", "b.  Fashion-MNIST, width 512: as much")):
        for f in FIELDS:
            rs = R[t][("mlp512", f)]
            ks = sorted(int(k) for k in rs[0]["final"]["msd"])
            ys = np.array([[r["final"]["msd"][str(k)] for k in ks] for r in rs]).mean(0)
            ax.plot(ks, ys, "o-", color=colors[f], lw=2, ms=5, mec="white", mew=0.8, zorder=3)
        ax.axvline(10000, color=de.GRAY, lw=1, ls=":")
        ax.text(9000, 0.0032, "horizon of a\ndecay-0.9999 EMA", fontsize=7.5, color=de.INK2, ha="right", va="bottom")
        ax.axhline(1, color=de.GRAY, lw=0.8)
        ax.text(12, 1.08, "1 = unrelated maps", fontsize=7.5, color=de.INK2, va="bottom")
        ax.set(xscale="log", yscale="log", ylim=(0.0025, 2.2), title=title, xlabel="lag (iterations)",
               ylabel="decorrelation r of the map (0 = same map)")
    # c: spin consistency, double softmax, per generator and data set
    ax = axes[0, 2]
    gens = list(GENS_ALL)
    for gi, g in enumerate(gens):
        for t, dx, filled in (("mnist", -0.16, False), ("fmnist", 0.16, True)):
            rs = R[t].get((g, "double"))
            if not rs:
                continue
            vals = [r["final"]["skew"]["1000"]["consistency"] for r in rs]
            ax.scatter([gi + dx] * len(vals), vals, s=34, zorder=3, linewidth=1.2,
                       facecolor=colors["double"] if filled else "white", edgecolor=colors["double"])
            ax.hlines(np.mean(vals), gi + dx - 0.1, gi + dx + 0.1, color=colors["double"], lw=2, zorder=2)
    ax.axhline(0.5, color=de.GRAY, lw=1, ls=(0, (4, 3)))
    ax.text(len(gens) - 0.55, 0.52, "spin threshold", fontsize=7.5, color=de.INK2, ha="right", va="bottom")
    ax.axhline(0, color=de.GRAY, lw=0.8)
    ax.text(len(gens) - 0.55, -0.62, "curl-free and λ = 0.01:\nno spin on either data set", fontsize=7.5,
            color=de.INK2, ha="right", va="bottom")
    ax.set_xticks(range(len(gens)), ["affine"] + [f"MLP-{g[3:]}" for g in gens[1:]])
    ax.set(ylim=(-0.7, 1.08), title="c.  A spin survives only on Fashion-MNIST",
           ylabel="consistency of the rotation (dot = seed)")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=6, mfc=colors["double"], mec=colors["double"],
                              label="Fashion-MNIST"),
                       Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=colors["double"], label="MNIST")],
              fontsize=8, loc="lower left", title="double softmax", title_fontsize=8)
    # d, e, f: FD of the weight average over the checkpoints it averages
    xs_win = {"10000": 1.5, "20000": 2.5, "50000": 3.5}
    for ax, t, g, title in ((axes[1, 0], "mnist", "mlp512", "d.  MNIST, width 512: no spin"),
                            (axes[1, 1], "fmnist", "mlp512", "e.  Fashion-MNIST, width 512: spin"),
                            (axes[1, 2], "fmnist", "mlp2048", "f.  Fashion-MNIST, width 2048: faster")):
        for fi, f in enumerate(FIELDS):
            dx = (fi - 1) * 0.09
            ema = np.array([r["final"]["weight_ema0.9999"]["fd"] / r["final"]["lagmatched0.9999"]["fd"]
                            for r in R[t][(g, f)]])
            ax.vlines(0 + dx, ema.min(), ema.max(), color=colors[f], lw=1, alpha=0.6)
            ax.plot([0 + dx], [ema.mean()], "o", color=colors[f], ms=6, mec="white", mew=0.8, zorder=3)
            rs = longavg(t, g, f)
            wins = sorted(rs[0]["windows"], key=int)
            rel = np.array([[r["windows"][w]["weight_avg"]["fd"] / r["windows"][w]["ckpts"]["fd"] for w in wins]
                            for r in rs])
            xs = [xs_win[w] + dx for w in wins]
            ax.vlines(xs, rel.min(0), rel.max(0), color=colors[f], lw=1, alpha=0.6)
            ax.plot(xs, rel.mean(0), "o-", color=colors[f], lw=2, ms=6, mec="white", mew=0.8, zorder=3)
        ax.axvline(0.75, color=de.GRID, lw=1.2)
        ax.axhline(1, color=de.GRAY, lw=0.8)
        ax.set_yscale("log")
        ticks = [0.75, 1, 1.5, 2, 3, 5, 7]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["−25%", "0", "+50%", "+100%", "+200%", "+400%", "+600%"])
        ax.set_xticks([0, 1.5, 2.5, 3.5], ["EMA,\ndecay 0.9999", "10,000", "20,000", "50,000"])
        ax.set(xlim=(-0.5, 4.0), ylim=(0.68, 7.8), title=title,
               xlabel="left: EMA;  right: uniform average over a window of (iterations)",
               ylabel="FD of the weight average vs what it averages")
    for a_ in axes.flat:
        de._grid(a_)
    fig.legend(handles=[Line2D([], [], color=colors[f], lw=2, marker="o", ms=5, mec="white", label=legend_name[f])
                        for f in FIELDS], loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.008, 0.955, "What moves", fontsize=10.5, fontweight="bold", color=de.INK)
    fig.text(0.008, 0.475, "What a long weight average costs (lines: mean of 3 seeds; whiskers: seed range)",
             fontsize=10.5, fontweight="bold", color=de.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.2)
    fig.savefig(out / "overview.png", dpi=150)
    plt.close(fig)

    # MNIST vs Fashion-MNIST at width 512, one row each: wander, rotate, cost of a 50,000-step weight average
    short = {"double": "with curl", "none-m": "curl-free", "double-lam": "λ = 0.01"}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    titles = {"mnist": ("MNIST: the map wanders", "MNIST: but does not rotate",
                        "MNIST: λ fixes it, curl-free does not"),
              "fmnist": ("Fashion-MNIST: the map wanders", "Fashion-MNIST: and rotates",
                         "Fashion-MNIST: λ fixes it, curl-free partly")}
    for row, t in enumerate(("mnist", "fmnist")):
        ax = axes[row, 0]
        for f in FIELDS:
            rs = R[t][("mlp512", f)]
            ks = sorted(int(k) for k in rs[0]["final"]["msd"])
            ys = np.array([[r["final"]["msd"][str(k)] for k in ks] for r in rs]).mean(0)
            ax.plot(ks, ys, "o-", color=colors[f], lw=2, ms=4.5, mec="white", mew=0.8, zorder=3)
        ax.axhline(1, color=de.GRAY, lw=0.8)
        ax.text(12, 1.1, "1 = unrelated maps", fontsize=7.5, color=de.INK2, va="bottom")
        ax.set(xscale="log", yscale="log", ylim=(0.0025, 2.4), title=titles[t][0],
               xlabel="lag (iterations)", ylabel="decorrelation r of the map (0 = same map)")
        ax = axes[row, 1]
        for fi, f in enumerate(FIELDS):
            vals = [r["final"]["skew"]["1000"]["consistency"] for r in R[t][("mlp512", f)]]
            ax.scatter([fi] * len(vals), vals, s=40, color=colors[f], edgecolor="white", linewidth=0.8, zorder=3)
            ax.hlines(np.mean(vals), fi - 0.2, fi + 0.2, color=colors[f], lw=2.5, zorder=2)
        ax.axhline(0.5, color=de.GRAY, lw=1, ls=(0, (4, 3)))
        ax.text(2.45, 0.53, "spin threshold", fontsize=7.5, color=de.INK2, ha="right", va="bottom")
        ax.axhline(0, color=de.GRAY, lw=0.8)
        ax.set_xticks(range(3), [short[f] for f in FIELDS])
        ax.set(xlim=(-0.55, 2.55), ylim=(-0.45, 1.0), title=titles[t][1],
               ylabel="consistency of the rotation (dot = seed)")
        ax = axes[row, 2]
        for fi, f in enumerate(FIELDS):
            rel = np.array([100 * (r["windows"]["50000"]["weight_avg"]["fd"] / r["windows"]["50000"]["ckpts"]["fd"] - 1)
                            for r in longavg(t, "mlp512", f)])
            ax.bar(fi, rel.mean(), width=0.62, color=colors[f], zorder=2)
            ax.scatter([fi] * len(rel), rel, s=16, color=de.INK, edgecolor="white", linewidth=0.6, zorder=3)
            ax.text(fi, max(rel.max(), 0) + 4, f"{rel.mean():+.0f}%".replace("-", "−"), ha="center", va="bottom", color=de.INK,
                    fontsize=9.5, fontweight="bold")
        ax.axhline(0, color=de.GRAY, lw=0.8)
        ax.set_xticks(range(3), [short[f] for f in FIELDS])
        ax.set(ylim=(-35, 140), title=titles[t][2],
               ylabel="FD change of a 50,000-step weight average (%)")
    for a_ in axes.flat:
        de._grid(a_)
    fig.legend(handles=[Line2D([], [], color=colors[f], lw=2, marker="o", ms=5, mec="white", label=legend_name[f])
                        for f in FIELDS], loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.008, 0.975, "MLP of width 512, 3 seeds", fontsize=8.5, color=de.INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.5)
    fig.savefig(out / "mnist_vs_fmnist.png", dpi=150)
    plt.close(fig)

    # the same 8 noise vectors: model, weight average, output average (seed 0)
    blocks =(("mnist", "mlp512", "double", "MNIST, width 512"),
              ("fmnist", "mlp2048", "double", "Fashion-MNIST, width 2048"),
              ("fmnist", "mlp2048", "double-lam", "Fashion-MNIST, width 2048, λ = 0.01"))
    fig, axes = plt.subplots(1, len(blocks), figsize=(13.5, 2.0))
    for bi, (ax, (t, g, f, title)) in enumerate(zip(axes, blocks)):
        smp = R[t][(g, f)][0]["samples"]
        rows = [np.concatenate([np.asarray(im, dtype=np.uint8).reshape(28, 28) for im in smp[k][:8]], 1)
                for k in ("live", "weight_ema", "output_ema")]
        ax.imshow(255 - np.concatenate(rows, 0), cmap="gray", vmin=0, vmax=255)
        ax.set_yticks([14, 42, 70], ["model", "weight EMA", "output EMA"] if bi == 0 else [], fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=9.5)
    fig.tight_layout(w_pad=1.5, pad=0.4)
    fig.savefig(out / "overview_samples.png", dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {out / 'overview.png'}, {out / 'mnist_vs_fmnist.png'}, {out / 'overview_samples.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--task", default="mnist")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--gens", default="", help="comma list; default: the CPU set")
    s.add_argument("--fields", default="", help="comma list; default: all three")
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("connect", help="weight vs output midpoints of saved late checkpoints")
    s.add_argument("--task", default="mnist")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=cmd_connect)
    s = sub.add_parser("longavg", help="uniform weight vs output averages of the saved late checkpoints")
    s.add_argument("--task", default="mnist,fmnist")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=cmd_longavg)
    s = sub.add_parser("report")
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(func=lambda a: report(a.smoke))
    s = sub.add_parser("fieldgeom", help="where the curl lives: 2-D sets vs 16-D latents")
    s.add_argument("--points", type=int, default=200)
    s.add_argument("--threads", type=int, default=4)
    s.set_defaults(func=cmd_fieldgeom)
    s = sub.add_parser("torque", help="the global push on a free rotation plane, 2-D vs 16-D")
    s.add_argument("--batches", type=int, default=400)
    s.add_argument("--threads", type=int, default=4)
    s.set_defaults(func=cmd_torque)
    s = sub.add_parser("pullback")
    s.add_argument("--points", type=int, default=20)
    s.set_defaults(func=cmd_pullback)
    s = sub.add_parser("overview", help="README figures from the finished runs: overview, mnist_vs_fmnist, overview_samples")
    s.set_defaults(func=cmd_overview)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
