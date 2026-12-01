"""Policy rollouts in a dynamics model.

Everything here takes the dynamics as an env-like object with `reset(key)` and
`step(state, action)` returning states with `.obs`, `.reward`, `.done`. A Brax env
satisfies this, and a learned world model can be wrapped to satisfy it too, so the
same code can measure returns in the sim, the "real" system, or a world model.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp

PolicyFn = Callable[[Any, jax.Array], jax.Array]  # (actor_params, obs) -> action


def rollout_return(env, policy_fn: PolicyFn, actor_params, init_state, horizon: int):
    """Undiscounted return of a deterministic policy from `init_state`.

    Rewards stop accumulating at the first `done` (the env is not reset). Returns
    (return, episode_length).
    """

    def body(carry, _):
        state, ret, alive, length = carry
        action = policy_fn(actor_params, state.obs)
        nstate = env.step(state, action)
        # `where` rather than multiply: a terminated sim can produce NaNs.
        ret = ret + jnp.where(alive, nstate.reward, 0.0)
        length = length + alive
        alive = alive * (1.0 - nstate.done)
        return (nstate, ret, alive, length), None

    init = (init_state, jnp.float32(0.0), jnp.float32(1.0), jnp.float32(0.0))
    (_, ret, _, length), _ = jax.lax.scan(body, init, None, length=horizon)
    return ret, length


def evaluate_policy(env, policy_fn: PolicyFn, actor_params, key, num_episodes: int, horizon: int):
    """Returns and lengths of `num_episodes` rollouts from independent resets."""
    states = jax.vmap(env.reset)(jax.random.split(key, num_episodes))
    return jax.vmap(lambda s: rollout_return(env, policy_fn, actor_params, s, horizon))(states)


def returns_for_params(env, policy_fn: PolicyFn, params_batch, init_state, horizon: int,
                       chunk_size: int | None = None):
    """Returns of many parameter vectors (stacked on axis 0) from one shared start state.

    This is the primitive behind post-update return distributions: every candidate
    policy is rolled out from the same reference state. `chunk_size` bounds memory by
    evaluating that many policies at a time.
    """
    f = lambda p: rollout_return(env, policy_fn, p, init_state, horizon)[0]
    return jax.lax.map(f, params_batch, batch_size=chunk_size)
