"""Actor/critic networks. Architecture and init follow jaxrl, as used by the paper."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


def default_init(scale: float = jnp.sqrt(2.0)):
    return nn.initializers.orthogonal(scale)


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activate_final: bool = False
    activation: Callable[[jax.Array], jax.Array] = nn.relu

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=default_init())(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activation(x)
        return x


class DeterministicActor(nn.Module):
    """TD3 actor: obs -> tanh-squashed action in [-1, 1]."""

    hidden_dims: Sequence[int]
    action_dim: int

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        h = MLP(self.hidden_dims, activate_final=True)(obs)
        return nn.tanh(nn.Dense(self.action_dim, kernel_init=default_init())(h))


class TanhGaussianActor(nn.Module):
    """SAC actor: obs -> (mean, log_std) of a Gaussian that is squashed by tanh."""

    hidden_dims: Sequence[int]
    action_dim: int

    @nn.compact
    def __call__(self, obs: jax.Array) -> Tuple[jax.Array, jax.Array]:
        h = MLP(self.hidden_dims, activate_final=True)(obs)
        mean = nn.Dense(self.action_dim, kernel_init=default_init())(h)
        log_std = nn.Dense(self.action_dim, kernel_init=default_init())(h)
        # Smooth rescaling into [LOG_STD_MIN, LOG_STD_MAX] (jaxrl's choice).
        log_std = LOG_STD_MIN + (LOG_STD_MAX - LOG_STD_MIN) * 0.5 * (1.0 + nn.tanh(log_std))
        return mean, log_std


def tanh_gaussian_sample(key, mean, log_std):
    """Reparameterized sample from tanh(N(mean, std)) and its log-probability."""
    std = jnp.exp(log_std)
    u = mean + std * jax.random.normal(key, mean.shape)
    action = jnp.tanh(u)
    gauss_logp = -0.5 * (((u - mean) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    # log|d tanh(u)/du| = log(1 - tanh(u)^2), written in a numerically stable form.
    log_det = 2.0 * (jnp.log(2.0) - u - jax.nn.softplus(-2.0 * u))
    return action, jnp.sum(gauss_logp - log_det, axis=-1)


class Critic(nn.Module):
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, obs: jax.Array, action: jax.Array) -> jax.Array:
        x = jnp.concatenate([obs, action], axis=-1)
        return jnp.squeeze(MLP((*self.hidden_dims, 1))(x), -1)


class DoubleCritic(nn.Module):
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, obs: jax.Array, action: jax.Array) -> Tuple[jax.Array, jax.Array]:
        return Critic(self.hidden_dims)(obs, action), Critic(self.hidden_dims)(obs, action)
