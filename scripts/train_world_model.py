"""Pretrain a world model on a run's saved replay buffer (one ensemble per seed, vmapped).

Seed i's model is trained only on seed i's buffer, so fine-tuning run i (initialized from
seed i of the same source run) uses a model that never saw the other seeds' data.

Outputs `<run_dir>/<out_name>/` (`config.json`, `params.msgpack`), which `scripts/finetune.py`
loads with `--rejection.rollouts wm` (the default path is `<init_from>/world_model`).

Logged to wandb (x-axis = gradient step):
  wm/train_loss, wm/holdout_{mse_normalized,obs_mse,reward_mse}: one-step errors.
  wm/policy_return_{model,env,abs_error}: return of each seed's final policy from s_I in the
    model vs in the run's own env (the quantity Algorithm 1 relies on).

Examples:
  python scripts/train_world_model.py results/hopper_td3_s0                 # sim world model
  python scripts/train_world_model.py results/hopper_real_td3 --wm.train-steps 200000
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro

from wmstab.agents.base import Batch
from wmstab.buffer import buffer_load
from wmstab.checkpoint import latest_buffer, load_run
from wmstab.config import WandbConfig, WorldModelConfig
from wmstab.envs import make_reference_env
from wmstab.evaluation import rollout_return
from wmstab.logger import Logger
from wmstab.world_model import (WorldModel, WorldModelEnv, fit_normalizer, save_world_model,
                                train_steps)


@dataclasses.dataclass
class Args:
    run_dir: tyro.conf.Positional[str]
    """Run whose final replay buffer (buffer_<step>.npz) the model is trained on."""
    wm: WorldModelConfig = dataclasses.field(default_factory=WorldModelConfig)
    out_name: str = "world_model"
    log_every: int = 5_000
    """Gradient steps between holdout evaluations / logs."""
    key: int = 0
    wandb: WandbConfig = dataclasses.field(
        default_factory=lambda: WandbConfig(group="world_model", tags=("world_model",)))


def shuffle_split(buf, key, holdout: int):
    """One seed: shuffle the transitions; returns (train buffer, held-out Batch)."""
    n = buf.capacity
    perm = jax.random.permutation(key, n)
    take = lambda x: x[perm]
    buf = buf.replace(obs=take(buf.obs), action=take(buf.action), reward=take(buf.reward),
                      mask=take(buf.mask), next_obs=take(buf.next_obs), done=take(buf.done),
                      q=take(buf.q), qd=take(buf.qd))
    hold = Batch(obs=buf.obs[n - holdout:], action=buf.action[n - holdout:],
                 reward=buf.reward[n - holdout:], mask=buf.mask[n - holdout:],
                 next_obs=buf.next_obs[n - holdout:])
    return buf.replace(size=jnp.int32(n - holdout)), hold


def main(args: Args) -> None:
    run_dir = Path(args.run_dir)
    cfg, agent, agent_states, _ = load_run(run_dir, load_buffer=False)
    path = latest_buffer(run_dir)
    if path is None:
        raise FileNotFoundError(f"No buffer_*.npz in {run_dir}")
    t0 = time.time()
    buf = buffer_load(path, sim_state=False)
    S, n = buf.size.shape[0], buf.capacity
    holdout = min(args.wm.holdout, n // 10)
    print(f"[wm] {run_dir.name}: {cfg.env.name}, physics {cfg.env.physics}, {S} seeds x {n} "
          f"transitions ({holdout} held out), loaded in {time.time() - t0:.0f}s", flush=True)

    ref_env = make_reference_env(cfg.env)
    model = WorldModel(args.wm, ref_env.observation_size, ref_env.action_size, cfg.env.name)
    k_split, k_init, k_train = jax.random.split(jax.random.PRNGKey(args.key), 3)
    train_buf, hold = jax.jit(jax.vmap(lambda b, k: shuffle_split(b, k, holdout)))(
        buf, jax.random.split(k_split, S))
    del buf
    norms = jax.jit(jax.vmap(fit_normalizer))(train_buf)
    states = jax.vmap(model.init)(jax.random.split(k_init, S), norms)
    tx = optax.adam(args.wm.lr)
    opt = jax.vmap(tx.init)(states.params)

    def make_chunk(num):
        return jax.jit(jax.vmap(lambda s, o, b, k: train_steps(model, tx, s, o, b, k, num)))

    evaluate = jax.jit(jax.vmap(model.evaluate))
    wb = dataclasses.replace(args.wandb, name=args.wandb.name or f"{run_dir.name}-world_model")
    logger = Logger(wb, wb.name, {"world_model": dataclasses.asdict(args), "source_buffer": str(path),
                                  "env": dataclasses.asdict(cfg.env)}, str(run_dir))

    chunks, done = {}, 0
    t0 = time.time()
    while done < args.wm.train_steps:
        num = min(args.log_every, args.wm.train_steps - done)
        chunks.setdefault(num, make_chunk(num))
        keys = jax.random.split(jax.random.fold_in(k_train, done), S)
        states, opt, loss = chunks[num](states, opt, train_buf, keys)
        done += num
        ev = jax.device_get(evaluate(states, hold))
        logger.log_seeds({"train_loss": np.asarray(loss), **ev}, done, prefix="wm/")
        print(f"[wm] step {done:>7d} | train loss {float(np.mean(loss)):.4f} | holdout "
              f"normalized mse {float(np.mean(ev['mse_normalized'])):.4f} | "
              f"{time.time() - t0:.0f}s", flush=True)

    # Fidelity where it matters: each seed's final policy, rolled out from s_I.
    H = cfg.env.episode_length
    init = ref_env.reset(jax.random.PRNGKey(0))

    def returns(state, wm):
        p = agent.actor_params(state)
        env_ret = rollout_return(ref_env, agent.policy, p, init, H)
        wm_env = WorldModelEnv(model, wm)
        wm_ret = rollout_return(wm_env, agent.policy, p, wm_env.init(init.obs), H)
        return env_ret, wm_ret

    (env_ret, env_len), (wm_ret, wm_len) = jax.device_get(jax.jit(jax.vmap(returns))(
        agent_states, states))
    fidelity = {"policy_return_env": env_ret, "policy_return_model": wm_ret,
                "policy_return_abs_error": np.abs(wm_ret - env_ret),
                "policy_length_env": env_len, "policy_length_model": wm_len}
    logger.log_seeds(fidelity, done, prefix="wm/")
    print(f"[wm] final policies from s_I: env return {np.mean(env_ret):.0f}, model return "
          f"{np.mean(wm_ret):.0f}, mean |error| {np.mean(np.abs(wm_ret - env_ret)):.0f}",
          flush=True)

    out = save_world_model(
        model, states, run_dir / args.out_name, source_buffer=str(path), train_steps=done,
        physics=dataclasses.asdict(cfg.env.physics),
        holdout_mse_normalized=float(np.mean(ev["mse_normalized"])),
        policy_return_abs_error=float(np.mean(np.abs(wm_ret - env_ret))))
    print(f"[wm] saved {out}", flush=True)
    logger.finish()


if __name__ == "__main__":
    main(tyro.cli(Args))
