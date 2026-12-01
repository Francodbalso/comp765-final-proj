"""Post-update return distributions and their statistics (ported from the paper's code).

Only the measurement tools live here. Rejection procedures (Algorithm 1) and world-model
variants are meant to be built on top of `post_update_returns`.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp

from wmstab.agents.base import Agent
from wmstab.buffer import ReplayBuffer, buffer_sample
from wmstab.evaluation import returns_for_params


# --- statistics --------------------------------------------------------------------
def histogram_mode(returns: jax.Array, nbins: int = 100) -> jax.Array:
    """Midpoint of the most populated bin of a `nbins` histogram (paper Sec. 3.1)."""
    hist, edges = jnp.histogram(returns, bins=nbins)
    b = jnp.argmax(hist)
    return 0.5 * (edges[b] + edges[b + 1])


def left_tail_probability(returns: jax.Array, alpha: float = 0.5, nbins: int = 100) -> jax.Array:
    """LTP_alpha = P[0 <= R < alpha * mode(R)] (paper Eq. 5)."""
    mode = histogram_mode(returns, nbins)
    return jnp.mean((returns >= 0) & (returns < alpha * mode))


def cvar(returns: jax.Array, alpha: float) -> jax.Array:
    """Lower-tail CVaR_alpha: mean of returns below the alpha-quantile."""
    q = jnp.quantile(returns, alpha)
    return q + jnp.minimum(returns - q, 0.0).mean() / alpha


def summarize(returns: jax.Array, cvar_alpha: float = 0.1) -> dict:
    mean = returns.mean()
    std = returns.std()
    skew = jnp.mean(((returns - mean) / (std + 1e-8)) ** 3)
    return {
        "mean": mean, "std": std, "skewness": skew,
        "ltp": left_tail_probability(returns), "mode": histogram_mode(returns),
        f"cvar{cvar_alpha:g}": cvar(returns, cvar_alpha),
    }


# --- sampling the post-update distribution -----------------------------------------
def post_update_actor_params(
    agent: Agent, state, buffer: ReplayBuffer, key, num_samples: int, batch_size: int,
    kind: Literal["actor", "full"] = "actor",
):
    """Stacked actor params after `num_samples` independent single updates (one seed).

    kind="actor": one actor-only gradient step on a fresh minibatch (the paper's choice).
    kind="full":  one full agent update (critic + actor), as proposed by the training loop.
    """
    def one(k):
        k_batch, k_upd = jax.random.split(k)
        batch = buffer_sample(buffer, k_batch, batch_size)
        if kind == "actor":
            new_state = agent.actor_step(state, batch, k_upd)
        else:
            # step=0 forces TD3's delayed actor update to run.
            new_state, _ = agent.update(state, batch, k_upd, jnp.int32(0))
        return agent.actor_params(new_state)

    return jax.vmap(one)(jax.random.split(key, num_samples))


def post_update_returns(
    agent: Agent, state, buffer: ReplayBuffer, env, init_state, key, num_samples: int,
    batch_size: int = 256, horizon: int = 1000, chunk_size: int | None = None,
    kind: Literal["actor", "full"] = "actor",
):
    """Samples of the post-update return R(u(theta, X)) from `init_state` in `env`.

    `env` may be the sim, the perturbed "real" system, or a world model wrapper.
    """
    params = post_update_actor_params(agent, state, buffer, key, num_samples, batch_size, kind)
    return returns_for_params(env, agent.policy, params, init_state, horizon, chunk_size)
