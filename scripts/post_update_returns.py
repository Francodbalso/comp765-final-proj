"""Post-update return distributions for every checkpoint of one or more training runs.

For each run, checkpoint and seed this script:
  1. rebuilds the replay buffer as it was at that checkpoint (a prefix of the saved final
     buffer, which is stored oldest-first),
  2. samples `num_samples` independent single updates of the policy (one actor-only
     gradient step on a fresh minibatch, as in Rahn et al. 2023),
  3. rolls every updated policy out from the deterministic reference state s_I and records
     its return R(u(theta, X)),
  4. logs summary statistics (mean, std, skewness, mode, LTP, CVaR, pre-update return) and
     the distribution as a wandb histogram, with the checkpoint step as the x-axis.

Raw returns are cached in `<run_dir>/post_update/<settings>/step_<step>.npz`, so a rerun (e.g.
after a timeout) skips finished checkpoints and only re-logs them.

`results_dir` can be a single run directory (it contains `config.json`) or a folder of run
directories. Each run gets its own wandb run.

Examples:
  python scripts/post_update_returns.py results/hopper_td3_s0_20261201-120000
  python scripts/post_update_returns.py results --steps 450000 950000 --num-samples 500
"""

from __future__ import annotations

import dataclasses
import time
import warnings
from pathlib import Path
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import tyro
from flax import serialization

from wmstab.buffer import ReplayBuffer
from wmstab.checkpoint import available_checkpoints, load_run
from wmstab.config import WandbConfig
from wmstab.envs import make_reference_env
from wmstab.evaluation import rollout_return
from wmstab.landscape import post_update_returns, summarize
from wmstab.logger import Logger, config_to_dict


@dataclasses.dataclass
class Args:
    results_dir: tyro.conf.Positional[str]
    """A run directory (with config.json) or a folder containing run directories."""
    steps: Optional[Tuple[int, ...]] = None
    """Checkpoint steps to evaluate. Default: every saved checkpoint."""
    num_samples: int = 1000
    """Post-update samples per seed and checkpoint."""
    kind: Literal["actor", "full"] = "actor"
    """`actor`: one actor-only gradient step (the paper). `full`: one full critic+actor update."""
    batch_size: Optional[int] = None
    """Minibatch size of the sampled update. Default: the run's training batch size."""
    horizon: Optional[int] = None
    """Rollout length. Default: the run's episode length."""
    seed_batch: int = 4
    """Seeds processed in parallel. Lower it if the GPU runs out of memory."""
    rollout_chunk: Optional[int] = None
    """Updated policies rolled out in parallel per seed. Default: all `num_samples`."""
    hist_bins: int = 100
    """Bins of the logged wandb histograms (wandb allows at most 512)."""
    key: int = 0
    """PRNG seed for minibatch sampling and update noise."""
    overwrite: bool = False
    """Recompute checkpoints whose cached returns already exist."""
    wandb: WandbConfig = dataclasses.field(
        default_factory=lambda: WandbConfig(group="post_update", tags=("post_update",))
    )


# --------------------------------------------------------------------------- loading
def find_runs(path: Path) -> list[Path]:
    if (path / "config.json").exists():
        return [path]
    runs = sorted(p.parent for p in path.glob("*/config.json"))
    if not runs:
        raise FileNotFoundError(f"No run directories (with config.json) found in {path}")
    return runs


def load_final_buffer(run_dir: Path) -> tuple[ReplayBuffer, int]:
    """The saved replay buffer on device (only the fields updates need) and its save step."""
    files = sorted(run_dir.glob("buffer_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise FileNotFoundError(f"No buffer_*.npz in {run_dir}")
    path = files[-1]
    data = np.load(path)
    size = int(data["size"])
    f = {k: jnp.asarray(data[k]) for k in ("obs", "action", "reward", "mask", "next_obs", "done")}
    lead = f["reward"].shape[:-1]            # seed axis
    empty = jnp.zeros((*lead, size, 0), jnp.float32)  # sim state is not needed here
    buf = ReplayBuffer(**f, q=empty, qd=empty, ptr=jnp.zeros(lead, jnp.int32),
                       size=jnp.full(lead, size, jnp.int32))
    return buf, int(path.stem.split("_")[1])


def buffer_at_step(buf: ReplayBuffer, saved_step: int, step: int, capacity: int) -> ReplayBuffer:
    """The replay buffer as it was right after `step` environment steps.

    The saved buffer holds the transitions of global steps [saved_step - n, saved_step) in
    order, where n is its size. At `step` the training buffer held [max(0, step - capacity),
    step). With capacity >= total steps (the default) that is a prefix, so only `size`
    changes and `buffer_sample` never reads past it.
    """
    n = buf.capacity
    first = saved_step - n
    lo, hi = max(0, step - capacity) - first, step - first
    if hi > n:
        raise ValueError(f"checkpoint step {step} is after the buffer was saved ({saved_step})")
    if lo < 0:
        warnings.warn(f"step {step}: transitions of global steps [{max(0, step - capacity)}, "
                      f"{first}) were overwritten before the buffer was saved; sampling from "
                      f"the {hi} saved ones only")
        lo = 0
    if lo > 0:  # move the window to the front so `buffer_sample` sees it as [0, size)
        roll = lambda x: jnp.roll(x, -lo, axis=1)
        buf = buf.replace(obs=roll(buf.obs), action=roll(buf.action), reward=roll(buf.reward),
                          mask=roll(buf.mask), next_obs=roll(buf.next_obs), done=roll(buf.done))
    return buf.replace(size=jnp.full_like(buf.size, hi - lo))


# --------------------------------------------------------------------------- computing
def make_compute_fn(agent, ref_env, args: Args, batch_size: int, horizon: int):
    init_state = ref_env.reset(jax.random.PRNGKey(0))  # deterministic: s_I
    chunk = args.rollout_chunk or args.num_samples

    def pre_update(state):
        return rollout_return(ref_env, agent.policy, agent.actor_params(state), init_state,
                              horizon)[0]

    def post_update(x):
        state, buffer, key = x
        return post_update_returns(agent, state, buffer, ref_env, init_state, key,
                                   args.num_samples, batch_size, horizon, chunk, args.kind)

    @jax.jit
    def compute(states, buffer, key):
        keys = jax.random.split(key, buffer.reward.shape[0])
        post = jax.lax.map(post_update, (states, buffer, keys), batch_size=args.seed_batch)
        pre = jax.vmap(pre_update)(states)
        return pre, post, jax.vmap(summarize)(post)

    return compute


def settings_dir(run_dir: Path, args: Args, batch_size: int, horizon: int) -> Path:
    name = f"{args.kind}_n{args.num_samples}_b{batch_size}_h{horizon}_k{args.key}"
    return run_dir / "post_update" / name


# --------------------------------------------------------------------------- logging
def log_checkpoint(logger: Logger, step: int, pre, post, stats, bins: int) -> dict:
    """Scalars per seed (+ seed mean/min/max) and histograms per seed and pooled."""
    metrics = {k: np.asarray(v) for k, v in stats.items()}
    metrics["pre_return"] = np.asarray(pre)
    metrics["mean_minus_pre"] = metrics["mean"] - metrics["pre_return"]
    logger.log_seeds(metrics, step, prefix="post_update/")

    if logger.run is not None:
        import wandb

        def hist(x):
            # float64: float32 cannot split a near-degenerate range into `bins` bins.
            x = np.asarray(x, np.float64)
            x = x[np.isfinite(x)]
            return wandb.Histogram(np_histogram=np.histogram(x, bins=bins)) if x.size else None

        hists = {f"post_update_hist/seed{i}": hist(r) for i, r in enumerate(post)}
        hists["post_update_hist/all_seeds"] = hist(post.reshape(-1))
        logger.log({k: v for k, v in hists.items() if v is not None}, step)
    return metrics


def evaluate_run(run_dir: Path, args: Args) -> None:
    steps_avail = available_checkpoints(run_dir)
    steps = sorted(args.steps) if args.steps else steps_avail
    missing = sorted(set(steps) - set(steps_avail))
    if missing:
        raise ValueError(f"{run_dir.name}: no checkpoints for steps {missing} (have {steps_avail})")

    cfg, agent, states0, _ = load_run(run_dir, steps[0], load_buffer=False)
    batch_size = args.batch_size or cfg.batch_size
    horizon = args.horizon or cfg.env.episode_length
    out_dir = settings_dir(run_dir, args, batch_size, horizon)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[post_update] {run_dir.name}: {cfg.env.name}/{cfg.algo}, {cfg.num_seeds} seeds, "
          f"steps {steps}\n[post_update] caching returns in {out_dir}", flush=True)

    ref_env = make_reference_env(cfg.env)
    compute = make_compute_fn(agent, ref_env, args, batch_size, horizon)
    buffer, saved_step, rows = None, None, []

    eval_args = dataclasses.asdict(args)
    eval_args.update(batch_size=batch_size, horizon=horizon, run_dir=str(run_dir))
    wb = dataclasses.replace(args.wandb, name=args.wandb.name or f"{run_dir.name}-post_update")
    logger = Logger(wb, wb.name, {"post_update": eval_args, **config_to_dict(cfg)}, str(run_dir))

    for step in steps:
        cache = out_dir / f"step_{step}.npz"
        if cache.exists() and not args.overwrite:
            d = np.load(cache)
            pre, post = d["pre"], d["post"]
            stats = jax.device_get(jax.vmap(summarize)(jnp.asarray(post)))
            print(f"[post_update] step {step}: loaded cached returns", flush=True)
        else:
            if buffer is None:
                t0 = time.time()
                buffer, saved_step = load_final_buffer(run_dir)
                print(f"[post_update] loaded buffer_{saved_step}.npz "
                      f"({time.time() - t0:.0f}s)", flush=True)
            states = serialization.from_bytes(
                states0, (run_dir / "checkpoints" / f"agent_{step}.msgpack").read_bytes())
            buf = buffer_at_step(buffer, saved_step, step, cfg.buffer_capacity)
            key = jax.random.fold_in(jax.random.PRNGKey(args.key), step)
            t0 = time.time()
            pre, post, stats = jax.device_get(compute(states, buf, key))
            del buf
            np.savez(cache, pre=pre, post=post, step=step)
            print(f"[post_update] step {step}: computed in {time.time() - t0:.0f}s", flush=True)

        n_bad = int((~np.isfinite(post)).sum())
        if n_bad:
            warnings.warn(f"step {step}: {n_bad} non-finite post-update returns")
        m = log_checkpoint(logger, step, pre, post, stats, args.hist_bins)
        print(f"[post_update]   seed means: pre {m['pre_return'].mean():.1f} | "
              f"post mean {np.nanmean(m['mean']):.1f} | LTP {np.nanmean(m['ltp']):.3f} | "
              f"CVaR0.1 {np.nanmean(m['cvar0.1']):.1f}", flush=True)
        for i in range(len(pre)):
            rows.append([step, i] + [float(m[k][i]) for k in m])
        cols = list(m)

    if logger.run is not None:
        import wandb
        logger.run.log({"post_update/table": wandb.Table(columns=["step", "seed"] + cols, data=rows)})
    logger.finish()
    del buffer


def main(args: Args) -> None:
    print(f"[post_update] devices: {jax.devices()}", flush=True)
    for run_dir in find_runs(Path(args.results_dir)):
        evaluate_run(run_dir, args)


if __name__ == "__main__":
    main(tyro.cli(Args))
