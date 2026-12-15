"""Algorithm 1 of Rahn et al. (2023), post-update-CVaR rejection, applied every K updates.

The trainer calls `PostUpdateRejection.after_chunk` after every jitted training chunk. Every
`interval` (K) updates, `check` compares two post-update return distributions per seed,
at the last accepted agent (the *anchor*) and at the current agent, and keeps the K updates
only if

    CVaR_alpha(current) >= (1 - tolerance) * CVaR_alpha(anchor).

Otherwise the agent reverts to the anchor. With K=1 this is the paper's algorithm, where
the anchor is theta and the current agent is the proposed update theta'.

Schedule, in environment steps (`start_training` = end of the warmup, D = `first_check_delay`):
  * up to `start_training + D`: no checks, every update is kept.
  * at `start_training + D`: the anchor becomes the current agent, and a `wm_init=scratch`
    world model is fit on everything collected so far (`pretrain`).
  * every K steps after that: `check`, which fine-tunes the world model first.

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
  * Online world-model fine-tuning optionally refits the normalizer on the whole buffer
    first, without changing the model's predictions (`WorldModel.renormalize`), and
    optionally biases its minibatches toward recent transitions (`wm_recent_sampling`).
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from wmstab.buffer import buffer_load, buffer_sample, buffer_sample_recent
from wmstab.checkpoint import latest_buffer
from wmstab.config import PhysicsConfig
from wmstab.envs import make_reference_env
from wmstab.evaluation import returns_for_params, rollout_return
from wmstab.landscape import cvar, left_tail_probability, post_update_actor_params
from wmstab.world_model import (WorldModel, WorldModelEnv, fit_normalizer, load_world_model,
                                save_world_model, train_steps)

PRETRAINED_FINETUNE_LR = 1e-4   # online fine-tuning of a loaded model (phase 1)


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
        self.env = self.wm_model = self.wm = self.wm_opt = None
        self.scratch = rc.rollouts == "wm" and rc.wm_init == "scratch"
        if rc.rollouts == "real":
            self.env = trainer.ref_env
        elif rc.rollouts == "sim":
            self.env = make_reference_env(dataclasses.replace(cfg.env, physics=PhysicsConfig()))
        elif self.scratch:
            # Fit in `pretrain` when the first-check delay ends.
            self.wm_model = WorldModel(rc.wm, trainer.obs_dim, trainer.act_dim, cfg.env.name)
            print(f"[reject] world model from scratch: fit on all data at step "
                  f"{cfg.start_training + rc.first_check_delay} ({rc.wm.train_steps} steps)",
                  flush=True)
        else:
            path = Path(rc.world_model or Path(cfg.init_from) / "world_model")
            self.wm_model, self.wm, info = load_world_model(path)
            self._check_seeds(info["num_seeds"], f"world model {path}")
            if info["env_name"] != cfg.env.name or info["obs_dim"] != trainer.obs_dim:
                raise ValueError(f"world model {path} is for {info['env_name']}, not {cfg.env.name}")
            print(f"[reject] world model: {path} (trained on {info.get('source_buffer')})",
                  flush=True)
        if self.wm_model is not None:
            self._build_wm_fns()

        self._check = jax.jit(self._build_check())
        policy, params = self.agent.policy, self.agent.actor_params
        ref_init = trainer.ref_env.reset(jax.random.PRNGKey(0))
        self._real_return = jax.jit(jax.vmap(lambda s: rollout_return(
            self.ref_env, policy, params(s), ref_init, self.horizon)[0]))

    def _check_seeds(self, n, what):
        if n != self.num_seeds:
            raise ValueError(f"{what} has {n} seeds, this run has {self.num_seeds}")

    # ------------------------------------------------------------------ world model
    def _build_wm_fns(self):
        rc, model, H = self.rc, self.wm_model, self.horizon
        lr = rc.wm_finetune_lr or (model.cfg.lr if self.scratch else PRETRAINED_FINETUNE_LR)
        self.refit = self.scratch if rc.wm_refit_normalizer is None else rc.wm_refit_normalizer
        self._wm_tx = optax.adam(lr)
        if rc.wm_finetune_steps:
            n = rc.wm_finetune_steps
            sample = buffer_sample
            if rc.wm_recent_sampling:
                sample = lambda b, k, bs: buffer_sample_recent(
                    b, k, bs, rc.wm_recent_window, rc.wm_recent_fraction)
            self._wm_finetune = jax.jit(jax.vmap(
                lambda s, o, b, k: train_steps(model, self._wm_tx, s, o, b, k, n, sample)))
            if self.wm is not None:
                self.wm_opt = jax.vmap(self._wm_tx.init)(self.wm.params)
        # Normalizer statistics read the whole buffer: one seed at a time keeps the
        # [capacity, obs + act] temporaries small.
        self._fit_norm = jax.jit(lambda buf: jax.lax.map(fit_normalizer, buf))
        self._refit_norm = jax.jit(lambda wm, buf: jax.lax.map(
            lambda x: model.renormalize(x[0], fit_normalizer(x[1])), (wm, buf)))
        if self.scratch:
            tx, n = optax.adam(model.cfg.lr), model.cfg.train_steps
            init = lambda k, norm: model.init(k, norm)

            def pretrain(norms, buf, k_init, k_fit):
                states = jax.vmap(init)(k_init, norms)
                opt = jax.vmap(tx.init)(states.params)
                states, _, loss = jax.vmap(
                    lambda s, o, b, k: train_steps(model, tx, s, o, b, k, n))(states, opt, buf, k_fit)
                return states, loss

            self._wm_pretrain = jax.jit(pretrain)

        policy, params = self.agent.policy, self.agent.actor_params

        def model_return(state, wm):
            env = WorldModelEnv(model, wm)
            return rollout_return(env, policy, params(state), env.init(self.ref_obs), H)[0]

        self._model_return = jax.jit(jax.vmap(model_return))

    def _wm_key(self, step: int, salt: int):
        return jax.random.fold_in(jax.random.PRNGKey(self.cfg.seed + salt), step)

    def _seed_keys(self, key):
        return jax.random.split(key, self.num_seeds)

    def _fidelity(self, agent_states) -> dict:
        """The agent's return from s_I in the world model and in the true env."""
        return {"model_return": np.asarray(self._model_return(agent_states, self.wm)),
                "real_return": np.asarray(self._real_return(agent_states))}

    def _update_wm(self, buffer, key) -> dict:
        """Online fine-tuning, every K steps: refit the normalizer (optional), then
        `wm_finetune_steps` gradient steps on this run's buffer."""
        metrics = {}
        if self.refit:
            self.wm = self._refit_norm(self.wm, buffer)
        if self.rc.wm_finetune_steps:
            self.wm, self.wm_opt, loss = self._wm_finetune(
                self.wm, self.wm_opt, buffer, self._seed_keys(key))
            metrics["wm_loss"] = np.asarray(loss)
        return metrics

    def pretrain(self, trainer, step: int) -> dict:
        """Fit a scratch world model on everything collected so far: normalizer, then
        `wm.train_steps` steps on uniform minibatches."""
        t0 = time.time()
        buf = trainer.carry.buffer
        k_init, k_fit = jax.random.split(self._wm_key(step, 30_000))
        self.wm, loss = self._wm_pretrain(self._fit_norm(buf), buf, self._seed_keys(k_init),
                                          self._seed_keys(k_fit))
        if self.rc.wm_finetune_steps:
            self.wm_opt = jax.vmap(self._wm_tx.init)(self.wm.params)
        metrics = {"wm_pretrain_loss": np.asarray(loss), **self._fidelity(trainer.carry.agent)}
        logged = trainer.logger.log_seeds(metrics, step, prefix="reject/")
        trainer.logger.log({"reject/wm_pretrain_seconds": time.time() - t0}, step)
        print(f"[reject] step {step:>8d} | world model fit on all data so far | loss "
              f"{float(np.mean(loss)):.4f} | return model "
              f"{metrics['model_return'].mean():.1f} vs real {metrics['real_return'].mean():.1f}"
              f" | {time.time() - t0:.0f}s", flush=True)
        return logged

    # ------------------------------------------------------------------ schedule
    def after_chunk(self, trainer, step: int) -> None:
        """Called by the trainer after every jitted chunk; runs whatever is due at `step`."""
        k = step - self.cfg.start_training
        delay = self.rc.first_check_delay
        if k == delay:   # Algorithm 1 starts: every update so far is kept
            self.anchor = _copy(trainer.carry.agent)
            if self.scratch:
                self.pretrain(trainer, step)
        if k > delay and k % self.rc.interval == 0:
            self.check(trainer, step)

    def finish(self, trainer) -> None:
        """End of training: save a world model learned during the run."""
        if self.scratch and self.wm is not None:
            path = save_world_model(self.wm_model, self.wm, trainer.run_dir / "world_model",
                                    source_buffer="online", train_env_steps=trainer.step)
            print(f"[reject] saved world model: {path}", flush=True)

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
        k_wm, k_check = jax.random.split(self._wm_key(step, 20_000))
        metrics = {}
        if self.wm is not None:
            metrics = self._update_wm(trainer.carry.buffer, k_wm)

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
