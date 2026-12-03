"""Algorithm 1 of Rahn et al. (2023), post-update-CVaR rejection, applied every K updates.

The trainer calls `PostUpdateRejection.check` after every `interval` (K) updates. For each
seed it compares two post-update return distributions, at the last accepted agent (the
*anchor*) and at the current agent, and keeps the K updates only if

    CVaR_alpha(current) >= (1 - tolerance) * CVaR_alpha(anchor).

Otherwise the agent reverts to the anchor. With K=1 this is the paper's algorithm, where
the anchor is theta and the current agent is the proposed update theta'.

Design choices (see `RejectionConfig` for the options):
  * Both distributions are re-estimated at every check, as in the paper's pseudocode. This
    is required when the world model or the replay buffer has changed since the last check.
  * Paired samples: the anchor's and the current agent's neighbors use the same random
    minibatches / Gaussian noise, so the comparison is not swamped by sampling noise.
  * Neighbors come from one actor-only update on a minibatch from the run's own (real)
    buffer, from the sim run's buffer, or from Gaussian parameter noise.
  * Returns are measured from the reference start state s_I, in the real env (oracle),
    the nominal sim, or a world model.
  * Replay data is never reverted: real transitions are the scarce resource.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from wmstab.buffer import buffer_load
from wmstab.checkpoint import latest_buffer
from wmstab.config import PhysicsConfig
from wmstab.envs import make_reference_env
from wmstab.evaluation import returns_for_params, rollout_return
from wmstab.landscape import cvar, left_tail_probability, post_update_actor_params
from wmstab.world_model import WorldModelEnv, load_world_model, train_steps


def _tree_where(cond, x, y):
    return jax.tree.map(
        lambda a, b: jnp.where(jnp.reshape(cond, cond.shape + (1,) * (a.ndim - cond.ndim)), a, b),
        x, y)


def _copy(tree):
    # Separate device buffers, so donating the trainer's carry never invalidates the anchor.
    return jax.tree.map(lambda x: jnp.array(x, copy=True), tree)


class PostUpdateRejection:
    def __init__(self, trainer):
        cfg, rc = trainer.cfg, trainer.cfg.rejection
        self.cfg, self.rc, self.agent = cfg, rc, trainer.agent
        self.num_seeds = cfg.num_seeds
        self.horizon = rc.horizon or cfg.env.episode_length
        self.batch_size = rc.perturbation_batch_size or cfg.batch_size
        self.anchor = _copy(trainer.carry.agent)
        self.checks, self.accepted = 0, np.zeros(cfg.num_seeds)

        # Where neighbors' minibatches come from (None: this run's own buffer, or unused).
        self.sim_buffer = None
        if rc.perturbation == "sim_buffer":
            path = rc.sim_buffer or latest_buffer(cfg.init_from)
            if path is None:
                raise FileNotFoundError(f"no buffer_*.npz in {cfg.init_from} for sim_buffer")
            self.sim_buffer = buffer_load(path, sim_state=False)
            self._check_seeds(self.sim_buffer.size.shape[0], f"sim buffer {path}")
            print(f"[reject] sim buffer for perturbations: {path}", flush=True)

        # The model the post-update returns are measured in.
        self.ref_env = trainer.ref_env
        self.ref_obs = trainer.ref_env.reset(jax.random.PRNGKey(0)).obs
        self.env = self.wm_model = self.wm = None
        if rc.rollouts == "real":
            self.env = trainer.ref_env
        elif rc.rollouts == "sim":
            self.env = make_reference_env(dataclasses.replace(cfg.env, physics=PhysicsConfig()))
        else:
            path = Path(rc.world_model or Path(cfg.init_from) / "world_model")
            self.wm_model, self.wm, info = load_world_model(path)
            self._check_seeds(info["num_seeds"], f"world model {path}")
            if info["env_name"] != cfg.env.name or info["obs_dim"] != trainer.obs_dim:
                raise ValueError(f"world model {path} is for {info['env_name']}, not {cfg.env.name}")
            print(f"[reject] world model: {path} (trained on {info.get('source_buffer')})",
                  flush=True)
            if rc.wm_finetune_steps:
                tx = optax.adam(rc.wm_finetune_lr)
                self.wm_opt = jax.vmap(tx.init)(self.wm.params)
                n = rc.wm_finetune_steps
                self._wm_finetune = jax.jit(jax.vmap(
                    lambda s, o, b, k: train_steps(self.wm_model, tx, s, o, b, k, n)))

        self._check = jax.jit(self._build_check())
        policy, params = self.agent.policy, self.agent.actor_params
        ref_init = trainer.ref_env.reset(jax.random.PRNGKey(0))
        self._real_return = jax.jit(jax.vmap(lambda s: rollout_return(
            self.ref_env, policy, params(s), ref_init, self.horizon)[0]))

    def _check_seeds(self, n, what):
        if n != self.num_seeds:
            raise ValueError(f"{what} has {n} seeds, this run has {self.num_seeds}")

    def due(self, step: int) -> bool:
        k = step - self.cfg.start_training
        return k > 0 and k % self.rc.interval == 0

    # ------------------------------------------------------------------ jitted check
    def _build_check(self):
        agent, rc, H = self.agent, self.rc, self.horizon
        N = rc.num_samples
        chunk = rc.rollout_chunk or 2 * N + 1

        def neighbors(state, buf, key):
            """N actor-parameter vectors around `state` ([N, ...] pytree)."""
            if rc.perturbation == "gaussian":
                leaves, treedef = jax.tree.flatten(agent.actor_params(state))

                def one(k):
                    ks = jax.random.split(k, len(leaves))
                    return jax.tree.unflatten(treedef, [
                        x + rc.perturbation_std * jax.random.normal(kk, x.shape, x.dtype)
                        for x, kk in zip(leaves, ks)])

                return jax.vmap(one)(jax.random.split(key, N))
            return post_update_actor_params(agent, state, buf, key, N, self.batch_size, "actor")

        def per_seed(x):
            anchor, current, buf, wm, key = x
            if self.wm_model is not None:
                env = WorldModelEnv(self.wm_model, wm)
                init = env.init(self.ref_obs)
            else:
                env, init = self.env, self.env.reset(jax.random.PRNGKey(0))
            # Same key for both: paired neighbors. The last candidate is the unperturbed
            # current agent, so its return in the rollout model comes for free.
            cands = jax.tree.map(lambda a, c, p: jnp.concatenate([a, c, p[None]]),
                                 neighbors(anchor, buf, key), neighbors(current, buf, key),
                                 agent.actor_params(current))
            rets = returns_for_params(env, agent.policy, cands, init, H, chunk)
            return rets[:N], rets[N:2 * N], rets[2 * N]

        def check(anchor, current, buf, wm, key):
            keys = jax.random.split(key, self.num_seeds)
            r_anchor, r_current, model_ret = jax.lax.map(
                per_seed, (anchor, current, buf, wm, keys), batch_size=rc.seed_batch)
            stats = lambda r, n: {
                f"cvar_{n}": jax.vmap(lambda x: cvar(x, rc.cvar_alpha))(r),
                f"mean_{n}": r.mean(-1),
                f"ltp_{n}": jax.vmap(left_tail_probability)(r),
            }
            return {**stats(r_anchor, "anchor"), **stats(r_current, "current"),
                    "model_return": model_ret}

        return check

    # ------------------------------------------------------------------ apply
    def _merge(self, accept, current, anchor):
        """Per seed: keep `current` where accepted, else revert to `anchor`.

        With `revert_critic=False` only the actor fields (actor, actor_target, actor_opt)
        revert; everything else keeps learning from the new data.
        """
        acc = jnp.asarray(accept)
        out = {}
        for f in dataclasses.fields(current):
            cur, anc = getattr(current, f.name), getattr(anchor, f.name)
            revert = self.rc.revert_critic or f.name.startswith("actor")
            out[f.name] = _tree_where(acc, cur, anc) if revert else cur
        return current.replace(**out)

    def check(self, trainer, step: int) -> dict:
        t0 = time.time()
        rc = self.rc
        key = jax.random.fold_in(jax.random.PRNGKey(self.cfg.seed + 20_000), step)
        k_wm, k_check = jax.random.split(key)
        metrics = {}
        if self.wm is not None and rc.wm_finetune_steps:
            self.wm, self.wm_opt, loss = self._wm_finetune(
                self.wm, self.wm_opt, trainer.carry.buffer, jax.random.split(k_wm, self.num_seeds))
            metrics["wm_loss"] = np.asarray(loss)

        buf = {"real_buffer": trainer.carry.buffer, "sim_buffer": self.sim_buffer,
               "gaussian": None}[rc.perturbation]
        current = trainer.carry.agent
        out = {k: np.asarray(v) for k, v in
               jax.device_get(self._check(self.anchor, current, buf, self.wm, k_check)).items()}
        accept = out["cvar_current"] >= (1.0 - rc.tolerance) * out["cvar_anchor"]
        if rc.rollouts != "real":  # how far the rollout model is from the real system
            out["real_return"] = np.asarray(self._real_return(current))

        merged = self._merge(accept, current, self.anchor)
        trainer.carry = trainer.carry.replace(agent=merged)
        self.anchor = _copy(merged)
        self.checks += 1
        self.accepted += accept

        metrics.update(out, accept=accept.astype(np.float64),
                       accept_rate=self.accepted / self.checks)
        logged = trainer.logger.log_seeds(metrics, step, prefix="reject/")
        trainer.logger.log({"reject/check_seconds": time.time() - t0}, step)
        print(f"[reject] step {step:>8d} | accepted {int(accept.sum())}/{self.num_seeds} | "
              f"CVaR anchor {out['cvar_anchor'].mean():.1f} -> current "
              f"{out['cvar_current'].mean():.1f} | {time.time() - t0:.0f}s", flush=True)
        return logged
