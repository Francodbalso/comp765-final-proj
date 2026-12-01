"""TD3 (Fujimoto et al., 2018), following the jaxrl implementation used by the paper."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import struct

from wmstab.agents.base import Agent, Batch, Params
from wmstab.config import TD3Config
from wmstab.networks import DeterministicActor, DoubleCritic


@struct.dataclass
class TD3State:
    actor: Params
    actor_target: Params
    actor_opt: optax.OptState
    critic: Params
    critic_target: Params
    critic_opt: optax.OptState


def _polyak(params, target, tau):
    return jax.tree.map(lambda p, t: tau * p + (1.0 - tau) * t, params, target)


class TD3(Agent):
    cfg: TD3Config

    def __init__(self, cfg: TD3Config, action_dim: int):
        super().__init__(cfg, action_dim)
        self.actor_def = DeterministicActor(cfg.hidden_dims, action_dim)
        self.critic_def = DoubleCritic(cfg.hidden_dims)
        self.actor_tx = optax.adam(cfg.actor_lr, eps=cfg.adam_eps)
        self.critic_tx = optax.adam(cfg.critic_lr, eps=cfg.adam_eps)

    def init(self, key, obs_dim):
        k_actor, k_critic = jax.random.split(key)
        obs = jnp.zeros((1, obs_dim))
        act = jnp.zeros((1, self.action_dim))
        actor = self.actor_def.init(k_actor, obs)["params"]
        critic = self.critic_def.init(k_critic, obs, act)["params"]
        return TD3State(
            actor=actor,
            actor_target=actor,
            actor_opt=self.actor_tx.init(actor),
            critic=critic,
            critic_target=critic,
            critic_opt=self.critic_tx.init(critic),
        )

    def policy(self, actor_params, obs):
        return self.actor_def.apply({"params": actor_params}, obs)

    def explore_action(self, state, obs, key):
        a = self.policy(state.actor, obs)
        a = a + self.cfg.exploration_noise * jax.random.normal(key, a.shape)
        return jnp.clip(a, -1.0, 1.0)

    # --- losses -------------------------------------------------------------------
    def _critic_step(self, state: TD3State, batch: Batch, key):
        cfg = self.cfg
        next_a = self.policy(state.actor_target, batch.next_obs)
        noise = jnp.clip(
            cfg.policy_noise * jax.random.normal(key, next_a.shape), -cfg.noise_clip, cfg.noise_clip
        )
        next_a = jnp.clip(next_a + noise, -1.0, 1.0)
        nq1, nq2 = self.critic_def.apply({"params": state.critic_target}, batch.next_obs, next_a)
        target_q = batch.reward + cfg.discount * batch.mask * jnp.minimum(nq1, nq2)
        target_q = jax.lax.stop_gradient(target_q)

        def loss_fn(params):
            q1, q2 = self.critic_def.apply({"params": params}, batch.obs, batch.action)
            loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
            return loss, {"critic_loss": loss, "q1": q1.mean(), "q2": q2.mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(state.critic)
        updates, opt = self.critic_tx.update(grads, state.critic_opt, state.critic)
        return state.replace(critic=optax.apply_updates(state.critic, updates), critic_opt=opt), info

    def _actor_loss(self, actor_params, critic_params, obs):
        a = self.policy(actor_params, obs)
        q1, q2 = self.critic_def.apply({"params": critic_params}, obs, a)
        loss = -jnp.minimum(q1, q2).mean()
        return loss, {"actor_loss": loss}

    def actor_step(self, state: TD3State, batch: Batch, key=None) -> TD3State:
        grads, _ = jax.grad(self._actor_loss, has_aux=True)(state.actor, state.critic, batch.obs)
        updates, opt = self.actor_tx.update(grads, state.actor_opt, state.actor)
        return state.replace(actor=optax.apply_updates(state.actor, updates), actor_opt=opt)

    # --- full update --------------------------------------------------------------
    def update(self, state: TD3State, batch: Batch, key, step):
        """One TD3 update. `step` (1-based update count) gates the delayed actor/target step.

        Keep `step` un-batched under vmap so the `lax.cond` stays a real branch.
        """
        state, info = self._critic_step(state, batch, key)

        def delayed(s):
            grads, ainfo = jax.grad(self._actor_loss, has_aux=True)(s.actor, s.critic, batch.obs)
            updates, opt = self.actor_tx.update(grads, s.actor_opt, s.actor)
            actor = optax.apply_updates(s.actor, updates)
            s = s.replace(
                actor=actor,
                actor_opt=opt,
                actor_target=_polyak(actor, s.actor_target, self.cfg.tau),
                critic_target=_polyak(s.critic, s.critic_target, self.cfg.tau),
            )
            return s, ainfo["actor_loss"]

        def skip(s):
            return s, jnp.float32(jnp.nan)

        state, actor_loss = jax.lax.cond(step % self.cfg.policy_delay == 0, delayed, skip, state)
        info["actor_loss"] = actor_loss
        return state, info
