"""Learned dynamics model that plugs into `evaluation` / `landscape` like a Brax env.

Design (see `WorldModelConfig`):
  * An ensemble of MLPs maps the normalized (obs, action) to the normalized
    (next_obs - obs, reward). Members are trained independently with MSE (each draws its own
    minibatches), and rollouts use the ensemble-mean prediction, so a rollout is
    deterministic like the simulator. Post-update return distributions then reflect only
    the policy perturbations, as in the paper.
  * Terminations are not learned: hopper/walker2d failures are a known function of the next
    observation (`TERMINATION`, copied from Brax's defaults), as in MBPO. halfcheetah never
    terminates. Other envs need a rule here before they can use world-model rollouts.
  * As with the agents, `WorldModel` holds only the network definition. Parameters and
    normalization statistics live in a `WorldModelState` pytree, so states can be vmapped
    over seeds and passed as traced inputs to jitted code (e.g. after online fine-tuning).

`WorldModelEnv(model, state)` has the `step(state, action)` interface that `evaluation` uses.
Build it inside traced code. Its states have `.obs`, `.reward` and `.done`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import serialization, struct

from wmstab.agents.base import Batch
from wmstab.buffer import ReplayBuffer, buffer_sample
from wmstab.config import WorldModelConfig
from wmstab.networks import MLP


# --- known termination rules (Brax defaults), evaluated on the next observation --------
# Observations are [z, q[2:], clip(qd, -10, 10)]: the root x position is excluded and the
# root z slot holds the torso height.
def _hopper_done(obs):
    # Brax: z > 0.7, |q[2]| < 0.2, and |(q[2:], qd)| < 100. The qd part always passes for
    # the clipped velocities in the observation.
    healthy = (obs[0] > 0.7) & (jnp.abs(obs[1]) < 0.2) & jnp.all(jnp.abs(obs[1:5]) < 100.0)
    return 1.0 - healthy.astype(jnp.float32)


def _walker2d_done(obs):
    healthy = (obs[0] > 0.8) & (obs[0] < 2.0) & (obs[1] > -1.0) & (obs[1] < 1.0)
    return 1.0 - healthy.astype(jnp.float32)


def _never_done(obs):
    return jnp.float32(0.0)


TERMINATION = {"hopper": _hopper_done, "walker2d": _walker2d_done, "halfcheetah": _never_done}


# --- model --------------------------------------------------------------------------
@struct.dataclass
class Normalizer:
    in_mean: jax.Array
    in_std: jax.Array
    out_mean: jax.Array
    out_std: jax.Array


@struct.dataclass
class WorldModelState:
    params: Any           # ensemble parameters, leading axis = member
    norm: Normalizer


def _inputs(obs, action):
    return jnp.concatenate([obs, action], axis=-1)


def _targets(obs, reward, next_obs):
    return jnp.concatenate([next_obs - obs, reward[..., None]], axis=-1)


def fit_normalizer(buf: ReplayBuffer, min_std: float = 1e-4) -> Normalizer:
    """Per-dimension mean/std over the valid entries of one seed's buffer."""
    valid = (jnp.arange(buf.capacity) < buf.size).astype(jnp.float32)[:, None]
    count = valid.sum()

    def stats(z):
        mean = (z * valid).sum(0) / count
        std = jnp.sqrt((((z - mean) ** 2) * valid).sum(0) / count)
        return mean, jnp.maximum(std, min_std)

    in_mean, in_std = stats(_inputs(buf.obs, buf.action))
    out_mean, out_std = stats(_targets(buf.obs, buf.reward, buf.next_obs))
    return Normalizer(in_mean, in_std, out_mean, out_std)


class WorldModel:
    def __init__(self, cfg: WorldModelConfig, obs_dim: int, act_dim: int, env_name: str):
        if env_name not in TERMINATION:
            raise ValueError(f"No termination rule for {env_name!r}; add one to TERMINATION")
        self.cfg, self.obs_dim, self.act_dim, self.env_name = cfg, obs_dim, act_dim, env_name
        self.net = MLP((*cfg.hidden_dims, obs_dim + 1), activation=nn.swish)
        self.done_fn = TERMINATION[env_name]

    def dummy_normalizer(self) -> Normalizer:
        i, o = self.obs_dim + self.act_dim, self.obs_dim + 1
        return Normalizer(jnp.zeros(i), jnp.ones(i), jnp.zeros(o), jnp.ones(o))

    def init(self, key, norm: Normalizer) -> WorldModelState:
        x = jnp.zeros((1, self.obs_dim + self.act_dim))
        keys = jax.random.split(key, self.cfg.ensemble_size)
        params = jax.vmap(lambda k: self.net.init(k, x)["params"])(keys)
        return WorldModelState(params=params, norm=norm)

    def renormalize(self, state: WorldModelState, norm: Normalizer) -> WorldModelState:
        """Swap in new normalization statistics without changing any prediction.

        The first layer absorbs the change of input statistics and the last layer the change
        of output statistics (exact up to float round-off). With in = (x - m) / s:
          first layer: W' = diag(s_new / s_old) W,   b' = b + ((m_new - m_old) / s_old) W;
          last layer:  W' = W diag(so_old / so_new), b' = (b so_old + mo_old - mo_new) / so_new.
        """
        old = state.norm
        params = dict(state.params)
        first, last = "Dense_0", f"Dense_{len(self.cfg.hidden_dims)}"
        w, b = params[first]["kernel"], params[first]["bias"]          # [E, in, h], [E, h]
        shift = (norm.in_mean - old.in_mean) / old.in_std
        params[first] = {"kernel": w * (norm.in_std / old.in_std)[None, :, None],
                         "bias": b + jnp.einsum("i,eih->eh", shift, w)}
        w, b = params[last]["kernel"], params[last]["bias"]            # [E, h, out], [E, out]
        params[last] = {"kernel": w * (old.out_std / norm.out_std),
                        "bias": (b * old.out_std + old.out_mean - norm.out_mean) / norm.out_std}
        return WorldModelState(params=params, norm=norm)

    def predict(self, state: WorldModelState, obs, action):
        """Ensemble-mean (next_obs, reward). Works for one transition or batched leading dims."""
        n = state.norm
        x = (_inputs(obs, action) - n.in_mean) / n.in_std
        y = jax.vmap(lambda p: self.net.apply({"params": p}, x))(state.params).mean(0)
        y = y * n.out_std + n.out_mean
        return obs + y[..., :-1], y[..., -1]

    def loss(self, params, norm: Normalizer, batch: Batch) -> jax.Array:
        """Sum over members of each member's MSE; batch fields have shape [members, B, ...]."""
        x = (_inputs(batch.obs, batch.action) - norm.in_mean) / norm.in_std
        y = (_targets(batch.obs, batch.reward, batch.next_obs) - norm.out_mean) / norm.out_std
        pred = jax.vmap(lambda p, xm: self.net.apply({"params": p}, xm))(params, x)
        return ((pred - y) ** 2).mean(axis=(1, 2)).sum()

    def evaluate(self, state: WorldModelState, batch: Batch) -> dict:
        """One-step errors of the ensemble mean on a [B, ...] batch (e.g. held-out data)."""
        next_obs, reward = self.predict(state, batch.obs, batch.action)
        n = state.norm
        err = (_targets(batch.obs, reward, next_obs) - _targets(batch.obs, batch.reward, batch.next_obs))
        return {
            "mse_normalized": ((err / n.out_std) ** 2).mean(),
            "obs_mse": ((next_obs - batch.next_obs) ** 2).mean(),
            "reward_mse": ((reward - batch.reward) ** 2).mean(),
        }


def train_steps(model: WorldModel, tx: optax.GradientTransformation, state: WorldModelState,
                opt_state, buffer: ReplayBuffer, key, num_steps: int,
                sample: Callable = buffer_sample):
    """`num_steps` gradient steps on minibatches from `buffer` (one seed; vmap over seeds).

    `sample(buffer, key, batch_size)` draws each member's minibatch (default: uniform).
    Returns (state, opt_state, mean per-member loss). Normalization stays fixed here; refit it
    beforehand with `WorldModel.renormalize(state, fit_normalizer(buffer))` if wanted.
    """
    E, B = model.cfg.ensemble_size, model.cfg.batch_size

    def body(carry, k):
        params, opt = carry
        batch = jax.vmap(lambda kk: sample(buffer, kk, B))(jax.random.split(k, E))
        loss, grads = jax.value_and_grad(model.loss)(params, state.norm, batch)
        updates, opt = tx.update(grads, opt, params)
        return (optax.apply_updates(params, updates), opt), loss / E

    (params, opt_state), losses = jax.lax.scan(
        body, (state.params, opt_state), jax.random.split(key, num_steps))
    return state.replace(params=params), opt_state, losses.mean()


# --- env-like wrapper ---------------------------------------------------------------
@struct.dataclass
class WorldModelEnvState:
    obs: jax.Array
    reward: jax.Array
    done: jax.Array


class WorldModelEnv:
    """One seed's world model behind the `step(state, action)` interface of `evaluation`."""

    def __init__(self, model: WorldModel, state: WorldModelState):
        self.model, self.state = model, state

    def init(self, obs) -> WorldModelEnvState:
        return WorldModelEnvState(obs=obs, reward=jnp.float32(0.0), done=jnp.float32(0.0))

    def step(self, s: WorldModelEnvState, action) -> WorldModelEnvState:
        obs, reward = self.model.predict(self.state, s.obs, action)
        # A diverging model counts as a failure rather than poisoning the return with NaNs.
        finite = jnp.all(jnp.isfinite(obs)) & jnp.isfinite(reward)
        done = jnp.maximum(self.model.done_fn(obs), 1.0 - finite.astype(jnp.float32))
        return WorldModelEnvState(obs=jnp.where(finite, obs, s.obs),
                                  reward=jnp.where(finite, reward, 0.0), done=done)


# --- save / load --------------------------------------------------------------------
def save_world_model(model: WorldModel, states: WorldModelState, path, **meta) -> Path:
    """Save per-seed states (leading axis = seed) and everything needed to rebuild them."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    num_seeds = jax.tree.leaves(states.norm)[0].shape[0]
    info = {"wm": dataclasses.asdict(model.cfg), "obs_dim": model.obs_dim,
            "act_dim": model.act_dim, "env_name": model.env_name, "num_seeds": num_seeds, **meta}
    (path / "config.json").write_text(json.dumps(info, indent=2))
    (path / "params.msgpack").write_bytes(serialization.to_bytes(jax.device_get(states)))
    return path


def load_world_model(path):
    """Returns (model, per-seed states, metadata dict) saved by `save_world_model`."""
    from wmstab.checkpoint import _from_dict

    path = Path(path)
    info = json.loads((path / "config.json").read_text())
    model = WorldModel(_from_dict(WorldModelConfig, info["wm"]), info["obs_dim"], info["act_dim"],
                       info["env_name"])
    keys = jax.random.split(jax.random.PRNGKey(0), info["num_seeds"])
    template = jax.vmap(lambda k: model.init(k, model.dummy_normalizer()))(keys)
    states = serialization.from_bytes(template, (path / "params.msgpack").read_bytes())
    return model, states, info
