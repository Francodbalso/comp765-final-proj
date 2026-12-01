"""Common agent interface.

Agents are stateless objects that hold network definitions and hyperparameters. All
learnable quantities live in an immutable pytree (the agent *state*), so states can be
vmapped over independent seeds, and over many candidate post-update parameter vectors.

Interface used by the rest of the codebase:
  init(key, obs_dim)            -> state
  explore_action(state, obs, k) -> action used for data collection
  policy(actor_params, obs)     -> deterministic action used for evaluation / rollouts
  update(state, batch, key, step) -> (state, metrics): one full training update
  actor_step(state, batch, key) -> state with one actor-only gradient step applied.
                                   This is the paper's post-update perturbation.
  actor_params(state)           -> the parameters `policy` consumes
"""

from __future__ import annotations

import abc
from typing import Any, Dict, Tuple

import jax
from flax import struct

Params = Any
Metrics = Dict[str, jax.Array]


@struct.dataclass
class Batch:
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    mask: jax.Array
    """0 at true terminal transitions (no bootstrap), 1 otherwise (incl. time-limit truncation)."""
    next_obs: jax.Array


class Agent(abc.ABC):
    def __init__(self, cfg, action_dim: int):
        self.cfg = cfg
        self.action_dim = action_dim

    @abc.abstractmethod
    def init(self, key: jax.Array, obs_dim: int) -> Any: ...

    @abc.abstractmethod
    def explore_action(self, state: Any, obs: jax.Array, key: jax.Array) -> jax.Array: ...

    @abc.abstractmethod
    def policy(self, actor_params: Params, obs: jax.Array) -> jax.Array: ...

    @abc.abstractmethod
    def update(
        self, state: Any, batch: Batch, key: jax.Array, step: jax.Array
    ) -> Tuple[Any, Metrics]: ...

    @abc.abstractmethod
    def actor_step(self, state: Any, batch: Batch, key: jax.Array) -> Any: ...

    @staticmethod
    def actor_params(state: Any) -> Params:
        return state.actor
