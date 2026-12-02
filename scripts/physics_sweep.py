"""Zero-shot evaluation of a trained checkpoint under perturbed physics.

Use it to choose the "real" system: we want a perturbation that clearly degrades the sim
policy without destroying it. For every physics setting and seed it measures
  * the deterministic return from the reference start state s_I (the paper's R(theta)),
  * `episodes` returns from noisy resets (training reset noise), their mean episode length,
    and the fall rate (fraction of episodes that terminate before `horizon`).
Every setting reuses the same reset keys (common random numbers), so differences between
settings come from the physics, not from the start states.

Settings: the nominal system, a one-at-a-time sweep of each factor in `factors` over
`scales`, and optionally a 2-D grid over a pair of factors (`--pair mass actuator`).

The physics scales are traced inputs (`envs.scale_system`), so one compiled function
evaluates every setting, `settings_batch` at a time.

Outputs, in `<run_dir>/<out_name>/`:
  step_<step>_per_seed.csv   one row per (setting, seed)
  step_<step>_summary.csv    one row per setting, aggregated over seeds
  step_<step>.npz            raw per-episode returns and lengths

Examples:
  python scripts/physics_sweep.py results/hopper_td3_s0
  python scripts/physics_sweep.py results --pair mass actuator --episodes 20
"""

from __future__ import annotations

import csv
import dataclasses
import time
from pathlib import Path
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from wmstab.checkpoint import load_run
from wmstab.envs import PERTURBABLE_BACKENDS, make_base_env, make_reference_env, scale_system
from wmstab.evaluation import rollout_return

Factor = Literal["mass", "friction", "actuator", "gravity"]
FACTORS = ("mass", "friction", "actuator", "gravity")


@dataclasses.dataclass
class Args:
    run_dir: tyro.conf.Positional[str]
    """A run directory (with config.json) or a folder containing run directories."""
    step: Optional[int] = None
    """Checkpoint step to evaluate. Default: the latest."""
    factors: Tuple[Factor, ...] = FACTORS
    """Factors swept one at a time (the others stay at 1.0)."""
    scales: Tuple[float, ...] = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
                                 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0)
    """Scales of the one-at-a-time sweeps."""
    pair: Optional[Tuple[Factor, Factor]] = None
    """Two factors to sweep jointly on a `pair_scales` x `pair_scales` grid."""
    pair_scales: Tuple[float, ...] = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
    episodes: int = 10
    """Noisy-reset episodes per seed and setting."""
    horizon: Optional[int] = None
    """Rollout length. Default: the run's episode length."""
    settings_batch: int = 8
    """Physics settings evaluated in parallel."""
    key: int = 0
    out_name: str = "physics_sweep"


def find_runs(path: Path) -> list[Path]:
    if (path / "config.json").exists():
        return [path]
    runs = sorted(p.parent for p in path.glob("*/config.json"))
    if not runs:
        raise FileNotFoundError(f"No run directories (with config.json) found in {path}")
    return runs


def build_settings(args: Args) -> tuple[list[str], np.ndarray]:
    """Sweep labels and [P, 4] scales (mass, friction, actuator, gravity); row 0 is nominal."""
    labels, rows = ["nominal"], [np.ones(4)]
    for f in args.factors:
        for s in args.scales:
            r = np.ones(4)
            r[FACTORS.index(f)] = s
            labels.append(f)
            rows.append(r)
    if args.pair:
        a, b = args.pair
        for sa in args.pair_scales:
            for sb in args.pair_scales:
                r = np.ones(4)
                r[FACTORS.index(a)], r[FACTORS.index(b)] = sa, sb
                labels.append(f"{a}x{b}")
                rows.append(r)
    return labels, np.asarray(rows, np.float32)


def make_eval_fn(cfg, agent, horizon: int):
    """jit(settings [B,4], actor params [S,...], reset keys [K]) -> per-setting results."""
    ref_env = make_reference_env(cfg.env)   # zero reset noise: s_I
    noisy_env = make_base_env(cfg.env)      # training reset noise
    envs = (ref_env, noisy_env)
    base = tuple(e.sys for e in envs)

    def per_setting(scales, params, keys):
        # Envs read `self.sys` at trace time, so swapping in a traced system here makes the
        # physics an input of the compiled function.
        for e, b in zip(envs, base):
            e.sys = scale_system(b, *scales)
        try:
            init = ref_env.reset(jax.random.PRNGKey(0))

            def one_seed(p):
                ref_ret, ref_len = rollout_return(ref_env, agent.policy, p, init, horizon)
                starts = jax.vmap(noisy_env.reset)(keys)
                rets, lens = jax.vmap(
                    lambda s: rollout_return(noisy_env, agent.policy, p, s, horizon))(starts)
                return ref_ret, ref_len, rets, lens

            return jax.vmap(one_seed)(params)
        finally:
            for e, b in zip(envs, base):
                e.sys = b

    return jax.jit(jax.vmap(per_setting, in_axes=(0, None, None)))


def sweep_run(run_dir: Path, args: Args) -> None:
    cfg, agent, states, _ = load_run(run_dir, args.step, load_buffer=False)
    if cfg.env.backend not in PERTURBABLE_BACKENDS:
        raise ValueError(f"{run_dir.name}: backend {cfg.env.backend!r} ignores perturbations")
    step = args.step or max(int(p.stem.split("_")[1])
                            for p in (run_dir / "checkpoints").glob("agent_*.msgpack"))
    horizon = args.horizon or cfg.env.episode_length
    labels, settings = build_settings(args)
    P, B = len(settings), args.settings_batch
    print(f"[sweep] {run_dir.name}: {cfg.env.name}/{cfg.algo} step {step}, {cfg.num_seeds} seeds, "
          f"{P} settings x {args.episodes} noisy episodes", flush=True)

    eval_fn = make_eval_fn(cfg, agent, horizon)
    params = agent.actor_params(states)
    keys = jax.random.split(jax.random.PRNGKey(args.key), args.episodes)

    out = {k: [] for k in ("ref_ret", "ref_len", "rets", "lens")}
    t0 = time.time()
    for i in range(0, P, B):
        chunk = settings[i:i + B]
        n = len(chunk)
        if n < B:  # pad with nominal rows so every call has the same shape (no recompile)
            chunk = np.concatenate([chunk, np.ones((B - n, 4), np.float32)])
        res = jax.device_get(eval_fn(jnp.asarray(chunk), params, keys))
        for k, v in zip(out, res):
            out[k].append(np.asarray(v)[:n])
        print(f"[sweep]   {min(i + B, P)}/{P} settings ({time.time() - t0:.0f}s)", flush=True)
    ref_ret, ref_len, rets, lens = (np.concatenate(out[k]) for k in out)  # [P,S], [P,S,K]

    out_dir = run_dir / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"step_{step}.npz", labels=np.array(labels), settings=settings,
             ref_return=ref_ret, ref_length=ref_len, returns=rets, lengths=lens,
             horizon=horizon)

    # Per (setting, seed) metrics, normalized by the same seed's nominal performance.
    ret_mean = rets.mean(-1)
    fall = (lens < horizon).mean(-1)
    ratio = ret_mean / ret_mean[0]
    ref_ratio = ref_ret / ref_ret[0]
    head = ["sweep", *FACTORS]
    with open(out_dir / f"step_{step}_per_seed.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head + ["seed", "ref_return", "ref_length", "return_mean", "return_std",
                           "length_mean", "fall_rate", "return_ratio", "ref_ratio"])
        for p in range(P):
            for s in range(ret_mean.shape[1]):
                w.writerow([labels[p], *settings[p].round(4), s, ref_ret[p, s], ref_len[p, s],
                            ret_mean[p, s], rets[p, s].std(), lens[p, s].mean(), fall[p, s],
                            ratio[p, s], ref_ratio[p, s]])

    q = lambda x, a: np.quantile(x, a, axis=1)
    summary = {
        "return_mean": ret_mean.mean(1), "ratio_median": q(ratio, 0.5),
        "ratio_q25": q(ratio, 0.25), "ratio_q75": q(ratio, 0.75), "ratio_min": ratio.min(1),
        "fall_rate": fall.mean(1), "seeds_below_half": (ratio < 0.5).mean(1),
        "ref_ratio_median": q(ref_ratio, 0.5),
    }
    with open(out_dir / f"step_{step}_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head + list(summary))
        for p in range(P):
            w.writerow([labels[p], *settings[p].round(4), *(float(v[p]) for v in summary.values())])

    print(f"\n[sweep] {run_dir.name}: nominal mean return {ret_mean[0].mean():.0f}, "
          f"fall rate {fall[0].mean():.2f}")
    print(f"{'sweep':>16s} {'m':>5s} {'f':>5s} {'a':>5s} {'g':>5s} | {'return':>7s} "
          f"{'ratio med [q25,q75]':>20s} {'min':>5s} {'fall':>5s} {'<0.5':>5s}")
    for p in range(1, P):
        m = settings[p]
        print(f"{labels[p]:>16s} {m[0]:5.2f} {m[1]:5.2f} {m[2]:5.2f} {m[3]:5.2f} | "
              f"{summary['return_mean'][p]:7.0f} {summary['ratio_median'][p]:6.2f} "
              f"[{summary['ratio_q25'][p]:4.2f},{summary['ratio_q75'][p]:5.2f}] "
              f"{summary['ratio_min'][p]:5.2f} {summary['fall_rate'][p]:5.2f} "
              f"{summary['seeds_below_half'][p]:5.2f}")
    print(f"[sweep] wrote {out_dir}", flush=True)


def main(args: Args) -> None:
    for run_dir in find_runs(Path(args.run_dir)):
        sweep_run(run_dir, args)


if __name__ == "__main__":
    main(tyro.cli(Args))
