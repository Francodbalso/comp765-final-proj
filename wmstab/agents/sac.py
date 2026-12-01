"""Soft Actor-Critic (Haarnoja et al., 2018), following the jaxrl implementation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import struct

from wmstab.agents.base import Agent, Batch, Params
from wmstab.config import SACConfig
from wmstab.networks import DoubleCritic, TanhGaussianActor, tanh_gaussian_sample


@struct.dataclass
class SACState:
    actor: Params
    actor_opt: optax.OptState
    critic: Params
    critic_target: Params
    critic_opt: optax.OptState
    log_temp: jax.Array
    temp_opt: optax.OptState


class SAC(Agent):
    cfg: SACConfig

    def __init__(self, cfg: SACConfig, action_dim: int):
        super().__init__(cfg, action_dim)
        self.actor_def = TanhGaussianActor(cfg.hidden_dims, action_dim)
        self.critic_def = DoubleCritic(cfg.hidden_dims)
        self.actor_tx = optax.adam(cfg.actor_lr, eps=cfg.adam_eps)
        self.critic_tx = optax.adam(cfg.critic_lr, eps=cfg.adam_eps)
        self.temp_tx = optax.adam(cfg.temp_lr, eps=cfg.adam_eps)
        self.target_entropy = (
            -action_dim / 2 if cfg.target_entropy is None else cfg.target_entropy
        )

    def init(self, key, obs_dim):
        k_actor, k_critic = jax.random.split(key)
        obs = jnp.zeros((1, obs_dim))
        act = jnp.zeros((1, self.action_dim))
        actor = self.actor_def.init(k_actor, obs)["params"]
        critic = self.critic_def.init(k_critic, obs, act)["params"]
        log_temp = jnp.log(jnp.float32(self.cfg.init_temperature))
        return SACState(
            actor=actor,
            actor_opt=self.actor_tx.init(actor),
            critic=critic,
            critic_target=critic,
            critic_opt=self.critic_tx.init(critic),
            log_temp=log_temp,
            temp_opt=self.temp_tx.init(log_temp),
        )

    def policy(self, actor_params, obs):
        """Deterministic policy used for evaluation: tanh of the Gaussian mean."""
        mean, _ = self.actor_def.apply({"params": actor_params}, obs)
        return jnp.tanh(mean)

    def _sample(self, actor_params, obs, key):
        mean, log_std = self.actor_def.apply({"params": actor_params}, obs)
        return tanh_gaussian_sample(key, mean, log_std)

    def explore_action(self, state, obs, key):
        a, _ = self._sample(state.actor, obs, key)
        return a

    def _critic_step(self, state: SACState, batch: Batch, key):
        cfg = self.cfg
        temp = jnp.exp(state.log_temp)
        next_a, next_logp = self._sample(state.actor, batch.next_obs, key)
        nq1, nq2 = self.critic_def.apply({"params": state.critic_target}, batch.next_obs, next_a)
        next_v = jnp.minimum(nq1, nq2) - temp * next_logp
        target_q = jax.lax.stop_gradient(batch.reward + cfg.discount * batch.mask * next_v)

        def loss_fn(params):
            q1, q2 = self.critic_def.apply({"params": params}, batch.obs, batch.action)
            loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
            return loss, {"critic_loss": loss, "q1": q1.mean(), "q2": q2.mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(state.critic)
        updates, opt = self.critic_tx.update(grads, state.critic_opt, state.critic)
        critic = optax.apply_updates(state.critic, updates)
        critic_target = jax.tree.map(
            lambda p, t: cfg.tau * p + (1 - cfg.tau) * t, critic, state.critic_target
        )
        return state.replace(critic=critic, critic_opt=opt, critic_target=critic_target), info

    def _actor_loss(self, actor_params, state: SACState, obs, key):
        temp = jnp.exp(state.log_temp)
        a, logp = self._sample(actor_params, obs, key)
        q1, q2 = self.critic_def.apply({"params": state.critic}, obs, a)
        loss = (temp * logp - jnp.minimum(q1, q2)).mean()
        return loss, {"actor_loss": loss, "entropy": -logp.mean()}

    def actor_step(self, state: SACState, batch: Batch, key) -> SACState:
        grads, _ = jax.grad(self._actor_loss, has_aux=True)(state.actor, state, batch.obs, key)
        updates, opt = self.actor_tx.update(grads, state.actor_opt, state.actor)
        return state.replace(actor=optax.apply_updates(state.actor, updates), actor_opt=opt)

    def update(self, state: SACState, batch: Batch, key, step=None):
        k_critic, k_actor = jax.random.split(key)
        state, info = self._critic_step(state, batch, k_critic)

        grads, ainfo = jax.grad(self._actor_loss, has_aux=True)(state.actor, state, batch.obs, k_actor)
        updates, aopt = self.actor_tx.update(grads, state.actor_opt, state.actor)
        state = state.replace(actor=optax.apply_updates(state.actor, updates), actor_opt=aopt)

        entropy = jax.lax.stop_gradient(ainfo["entropy"])

        def temp_loss(log_temp):
            return jnp.exp(log_temp) * (entropy - self.target_entropy)

        tgrad = jax.grad(temp_loss)(state.log_temp)
        tupd, topt = self.temp_tx.update(tgrad, state.temp_opt, state.log_temp)
        state = state.replace(log_temp=optax.apply_updates(state.log_temp, tupd), temp_opt=topt)

        info.update(ainfo)
        info["temperature"] = jnp.exp(state.log_temp)
        return state, info
