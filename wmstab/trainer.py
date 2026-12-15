"""Off-policy training loop (TD3 / SAC) with all seeds vmapped in one process.

Design for extension:
  * All mutable training data lives in one pytree, `TrainCarry` (agents, buffers, env
    states, RNG keys), each field with a leading seed axis. Later phases (e.g. a
    post-update-CVaR rejection phase, world-model fitting, fine-tuning on the "real"
    system) can take `trainer.carry` and operate on it directly.
  * Collection + updates are fused into one jitted `lax.scan` over `cfg.chunk_length`
    steps. Python only runs between chunks (logging, Algorithm 1 checks, evaluation,
    checkpoints, hooks). The chunk is `log_interval` steps, or gcd(log_interval,
    rejection.interval) with Algorithm 1, so checks can happen every K updates while
    `train/*` is still logged every `log_interval` steps (aggregated over the chunks).
  * `Trainer.hooks` are called every `log_interval` steps as `hook(trainer, metrics)`.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from wmstab.agents import make_agent
from wmstab.buffer import ReplayBuffer, buffer_add, buffer_init, buffer_sample, buffer_save
from wmstab.checkpoint import load_agent_states, load_config, save_agent, save_config
from wmstab.config import TrainConfig
from wmstab.envs import make_base_env, make_reference_env, make_train_env
from wmstab.evaluation import evaluate_policy, rollout_return
from wmstab.logger import Logger, config_to_dict


@struct.dataclass
class TrainCarry:
    agent: object
    buffer: ReplayBuffer
    env_state: object
    key: jax.Array


def _tree_where(cond, x, y):
    return jax.tree.map(lambda a, b: jnp.where(jnp.reshape(cond, cond.shape + (1,) * (a.ndim - cond.ndim)), a, b), x, y)


def run_stamp() -> str:
    """Timestamp for default run names, plus the SLURM job id when there is one, so jobs
    that start in the same second never share a run directory."""
    job = os.environ.get("SLURM_JOB_ID")
    return f"{datetime.now():%Y%m%d-%H%M%S}" + (f"_j{job}" if job else "")


def default_run_name(cfg: TrainConfig) -> str:
    """`{env}_{algo}[_{alg1 tag}]_s{seed}_{stamp}`."""
    tag = cfg.rejection.method_tag()
    return f"{cfg.env.name}_{cfg.algo}{'_' + tag if tag else ''}_s{cfg.seed}_{run_stamp()}"


class Trainer:
    def __init__(self, cfg: TrainConfig, logger: Logger | None = None):
        cfg.validate()
        self.cfg = cfg
        self.run_name = cfg.run_name or default_run_name(cfg)
        self.run_dir = Path(cfg.out_dir) / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.run_dir)
        self.logger = logger or Logger(cfg.wandb, self.run_name, config_to_dict(cfg), str(self.run_dir))
        self.hooks: List[Callable[["Trainer", dict], None]] = []

        self.env = make_train_env(cfg.env)
        self.eval_env = make_base_env(cfg.env)       # training reset noise, no time limit
        self.ref_env = make_reference_env(cfg.env)   # deterministic start state s_I
        self.obs_dim = self.env.observation_size
        self.act_dim = self.env.action_size
        self.agent = make_agent(cfg.algo, cfg.agent_config, self.act_dim)

        self.step = 0          # environment steps taken per seed
        self.chunk = cfg.chunk_length
        self._window = []      # per-chunk (env_info, upd_info) since the last train/* log
        self._window_time = 0.0
        self.carry = self._init_carry()
        self._build_fns()
        self.rejection = None
        if cfg.rejection.enabled:
            from wmstab.rejection import PostUpdateRejection
            self.rejection = PostUpdateRejection(self)

    # ------------------------------------------------------------------ setup
    def _init_carry(self) -> TrainCarry:
        cfg = self.cfg
        seeds = jnp.arange(cfg.seed, cfg.seed + cfg.num_seeds)
        keys = jax.vmap(jax.random.PRNGKey)(seeds)
        split = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
        k_agent, k_env, k_carry = split[:, 0], split[:, 1], split[:, 2]

        agent_state = jax.vmap(lambda k: self.agent.init(k, self.obs_dim))(k_agent)
        if cfg.init_from:
            agent_state = self._load_init_agent(agent_state)
        env_state = jax.jit(jax.vmap(self.env.reset))(k_env)
        nq = env_state.pipeline_state.q.shape[-1] if cfg.store_sim_state else 0
        nqd = env_state.pipeline_state.qd.shape[-1] if cfg.store_sim_state else 0
        buffer = jax.vmap(
            lambda _: buffer_init(cfg.buffer_capacity, self.obs_dim, self.act_dim, nq, nqd)
        )(seeds)
        carry = TrainCarry(agent=agent_state, buffer=buffer, env_state=env_state, key=k_carry)
        # Targets start as the same arrays as the online nets; give every leaf its own
        # buffer so the carry can be donated to the jitted chunk functions.
        return jax.tree.map(lambda x: jnp.array(x, copy=True), carry)

    def _load_init_agent(self, template):
        """Every seed's agent (networks + optimizer states) from `cfg.init_from`."""
        cfg = self.cfg
        src = load_config(cfg.init_from)
        mismatch = [n for n, a, b in [
            ("algo", src.algo, cfg.algo), ("num_seeds", src.num_seeds, cfg.num_seeds),
            ("env.name", src.env.name, cfg.env.name),
            ("hidden_dims", src.agent_config.hidden_dims, cfg.agent_config.hidden_dims)] if a != b]
        if mismatch:
            raise ValueError(f"init_from run {cfg.init_from} differs in {mismatch}")
        print(f"[wmstab] initializing agents from {cfg.init_from} "
              f"(step {cfg.init_step or 'latest'})", flush=True)
        return load_agent_states(cfg.init_from, cfg.init_step, template)

    def _build_fns(self):
        cfg, env, agent = self.cfg, self.env, self.agent

        def env_step(c: TrainCarry, random_actions: bool):
            """One environment step + buffer insert + reset-on-done, for one seed."""
            key, k_act, k_reset = jax.random.split(c.key, 3)
            s = c.env_state
            if random_actions:
                action = jax.random.uniform(k_act, (self.act_dim,), minval=-1.0, maxval=1.0)
            else:
                action = agent.explore_action(c.agent, s.obs, k_act)
            ns = env.step(s, action)
            terminal = ns.done * (1.0 - ns.info["truncation"])
            tr = dict(obs=s.obs, action=action, reward=ns.reward, mask=1.0 - terminal,
                      next_obs=ns.obs, done=ns.done)
            if cfg.store_sim_state:
                tr.update(q=s.pipeline_state.q, qd=s.pipeline_state.qd)
            buffer = buffer_add(c.buffer, tr)
            ep = ns.info["episode_metrics"]
            info = {"ep_done": ns.done, "ep_return": ns.done * ep["sum_reward"],
                    "ep_length": ns.done * ep["length"]}
            next_state = _tree_where(ns.done > 0, env.reset(k_reset), ns)
            return c.replace(buffer=buffer, env_state=next_state, key=key), info

        def update(c: TrainCarry, update_step):
            key, k_batch, k_upd = jax.random.split(c.key, 3)
            batch = buffer_sample(c.buffer, k_batch, cfg.batch_size)
            agent_state, info = agent.update(c.agent, batch, k_upd, update_step)
            return c.replace(agent=agent_state, key=key), info

        v_env_step = jax.vmap(env_step, in_axes=(0, None))
        # `update_step` stays un-batched so TD3's delayed-update `lax.cond` is a real branch.
        v_update = jax.vmap(update, in_axes=(0, None))
        n = self.chunk

        random_warmup = cfg.warmup_actions == "random"

        def collect_chunk(carry):
            def body(c, _):
                return v_env_step(c, random_warmup)
            return jax.lax.scan(body, carry, None, length=n)

        def train_chunk(carry, first_update):
            def body(c, t):
                c, env_info = v_env_step(c, False)
                c, upd_info = v_update(c, t)
                return c, (env_info, upd_info)
            return jax.lax.scan(body, carry, first_update + jnp.arange(n, dtype=jnp.int32))

        self._collect_chunk = jax.jit(collect_chunk, donate_argnums=0)
        self._train_chunk = jax.jit(train_chunk, donate_argnums=0)

        def evaluate(agent_states, key):
            def one_seed(state, k):
                params = agent.actor_params(state)
                rets, lens = evaluate_policy(self.eval_env, agent.policy, params, k,
                                             cfg.eval_episodes, cfg.env.episode_length)
                ref_state = self.ref_env.reset(k)
                ref_ret, ref_len = rollout_return(self.ref_env, agent.policy, params, ref_state,
                                                  cfg.env.episode_length)
                return {"return": rets.mean(), "return_std": rets.std(), "length": lens.mean(),
                        "ref_return": ref_ret, "ref_length": ref_len}
            keys = jax.random.split(key, cfg.num_seeds)
            return jax.vmap(one_seed)(agent_states, keys)

        self._evaluate = jax.jit(evaluate)

    # ------------------------------------------------------------------ running
    def train_steps(self, num_steps: int) -> None:
        """Advance every seed by `num_steps` environment steps (multiple of the chunk length)."""
        cfg, n = self.cfg, self.chunk
        assert num_steps % n == 0, f"num_steps must be a multiple of the chunk length ({n})"
        for _ in range(num_steps // n):
            t0 = time.time()
            if self.step < cfg.start_training:
                self.carry, env_info = self._collect_chunk(self.carry)
                upd_info = {}
            else:
                first_update = self.step - cfg.start_training + 1
                self.carry, (env_info, upd_info) = self._train_chunk(self.carry, jnp.int32(first_update))
            self.step += n
            self._window.append(jax.device_get((env_info, upd_info)))
            self._window_time += time.time() - t0   # training time only (no checks/evals)

            metrics = None
            if self.step % cfg.log_interval == 0:
                metrics = self._window_metrics()
                self.logger.log_seeds(metrics, self.step, prefix="train/")
            # Algorithm 1 before eval/checkpoint, so both see the accepted (or reverted) agent.
            if self.rejection is not None:
                self.rejection.after_chunk(self, self.step)
            if self.step % cfg.eval_interval == 0 or self.step == cfg.total_steps:
                self.evaluate()
            if self.step in cfg.checkpoint_steps or self.step == cfg.total_steps:
                save_agent(self.carry.agent, self.run_dir, self.step)
            if metrics is not None:
                for hook in self.hooks:
                    hook(self, metrics)

    def _window_metrics(self) -> dict:
        """train/* metrics over the chunks since the last log (one `log_interval` window)."""
        envs, upds = zip(*self._window)
        cat = lambda *xs: np.concatenate(xs, axis=0)   # time axis
        env_info = jax.tree.map(cat, *envs)
        upd_info = jax.tree.map(cat, *upds) if upds[0] else {}
        metrics = self._chunk_metrics(env_info, upd_info)
        steps = len(self._window) * self.chunk
        metrics["sps"] = np.array(steps * self.cfg.num_seeds / self._window_time)
        self._window, self._window_time = [], 0.0
        return metrics

    def _chunk_metrics(self, env_info, upd_info) -> dict:
        env_info = jax.device_get(env_info)
        n_done = env_info["ep_done"].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = {
                "episode_return": np.where(n_done > 0, env_info["ep_return"].sum(0) / n_done, np.nan),
                "episode_length": np.where(n_done > 0, env_info["ep_length"].sum(0) / n_done, np.nan),
            }
        for k, v in jax.device_get(upd_info).items():
            out[k] = np.nanmean(v, axis=0) if np.isfinite(v).any() else np.full(v.shape[1:], np.nan)
        return out

    def evaluate(self) -> dict:
        key = jax.random.fold_in(jax.random.PRNGKey(self.cfg.seed + 10_000), self.step)
        metrics = jax.device_get(self._evaluate(self.carry.agent, key))
        print(f"[wmstab] step {self.step:>8d} | eval return (per seed): "
              f"{np.array2string(np.asarray(metrics['return']), precision=1)} | "
              f"ref return: {np.array2string(np.asarray(metrics['ref_return']), precision=1)}",
              flush=True)
        return self.logger.log_seeds(metrics, self.step, prefix="eval/")

    def save_buffer(self) -> Path:
        path = self.run_dir / f"buffer_{self.step}.npz"
        buffer_save(self.carry.buffer, path)
        return path

    def run(self) -> None:
        cfg = self.cfg
        print(f"[wmstab] run dir: {self.run_dir}")
        self.train_steps(cfg.total_steps - self.step)
        if self.rejection is not None:
            self.rejection.finish(self)
        if cfg.save_buffer:
            print(f"[wmstab] saved buffer: {self.save_buffer()}")
        self.logger.finish()
