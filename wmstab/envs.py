"""Brax environment construction, physics perturbations, and resets to stored states.

"Sim" and "real" are the same Brax environment with different `PhysicsConfig`s.
"""

from __future__ import annotations

import warnings
from typing import Optional

import jax
import jax.numpy as jnp
from brax import envs
from brax.envs.base import Env, State
from brax.envs.wrappers.training import EpisodeWrapper

from wmstab.config import EnvConfig, PhysicsConfig

# Brax prints a deprecation notice pointing to MJX / MuJoCo Playground on every env build.
warnings.filterwarnings("ignore", message=".*not actively being maintained.*")

PERTURBABLE_BACKENDS = ("generalized", "mjx")


def apply_physics(sys, physics: PhysicsConfig, backend: str):
    """Returns a copy of a Brax `System` with the physics perturbation applied.

    Brax keeps two parallel parameter sets: MuJoCo `Model` fields (read by the `mjx`
    backend) and Brax-specific fields such as `link.inertia` / `actuator.gear` (read by
    `generalized`). Both are scaled so the perturbation means the same thing on either
    backend. The `positional` and `spring` backends ignore mass changes, so perturbations
    are refused there.
    """
    if physics.is_nominal():
        return sys
    if backend not in PERTURBABLE_BACKENDS:
        raise ValueError(
            f"Physics perturbations are only supported on {PERTURBABLE_BACKENDS}, got {backend!r}"
        )
    return scale_system(sys, physics.mass_scale, physics.friction_scale,
                        physics.actuator_scale, physics.gravity_scale)


def scale_system(sys, mass, friction, actuator, gravity):
    """`apply_physics` without Python branching, so the scales may be traced arrays.

    This lets one jitted function evaluate (or vmap over) many physics settings: set
    `env.sys = scale_system(base_sys, ...)` inside the traced function. A scale of 1.0
    leaves its fields bit-identical. No backend check: use only on `PERTURBABLE_BACKENDS`.
    """
    return sys.tree_replace({
        "body_mass": sys.body_mass * mass,
        "body_inertia": sys.body_inertia * mass,
        "body_subtreemass": sys.body_subtreemass * mass,
        "link.inertia.mass": sys.link.inertia.mass * mass,
        "link.inertia.i": sys.link.inertia.i * mass,
        "geom_friction": sys.geom_friction.at[:, 0].multiply(friction),
        "actuator_gear": sys.actuator_gear.at[:, 0].multiply(actuator),
        "actuator.gear": sys.actuator.gear * actuator,
        "gravity": sys.gravity * gravity,
        "opt.gravity": sys.opt.gravity * gravity,
    })


def make_base_env(cfg: EnvConfig, reset_noise_scale: Optional[float] = None) -> Env:
    """Unwrapped Brax env with the configured physics. No episode limit, no auto-reset."""
    kwargs = {"backend": cfg.backend}
    noise = cfg.reset_noise_scale if reset_noise_scale is None else reset_noise_scale
    if noise is not None:
        kwargs["reset_noise_scale"] = noise
    env = envs.get_environment(cfg.name, **kwargs)
    # PipelineEnv reads `self.sys` at trace time, so replacing it before jit is sufficient.
    env.sys = apply_physics(env.sys, cfg.physics, cfg.backend)
    return env


def make_train_env(cfg: EnvConfig) -> Env:
    """Env used for data collection: adds step counting and `info['truncation']`."""
    return EpisodeWrapper(make_base_env(cfg), cfg.episode_length, action_repeat=1)


def make_reference_env(cfg: EnvConfig) -> Env:
    """Deterministic env whose reset is always the reference initial state s_I.

    This matches the paper's return landscape R(theta) = G_theta(s_I), which uses zero
    initial-state noise so returns depend only on the policy parameters.
    """
    return make_base_env(cfg, reset_noise_scale=0.0)


def reset_to(env: Env, template: State, q: jax.Array, qd: jax.Array) -> State:
    """Builds an env `State` from stored simulator coordinates (e.g. from the replay buffer).

    `template` is any state from `env.reset` and supplies the metric/info structure.
    Uses the env's own observation function so observations match those seen in training.
    The restart is exact only up to float32 round-off (derived kinematics are recomputed),
    and long rollouts in these dynamics can amplify that difference.
    """
    base = env.unwrapped
    pipeline_state = base.pipeline_init(q, qd)
    obs = base._get_obs(pipeline_state)  # pylint: disable=protected-access
    zeros = lambda x: jnp.zeros_like(x)
    return template.replace(
        pipeline_state=pipeline_state,
        obs=obs,
        reward=jnp.zeros_like(template.reward),
        done=jnp.zeros_like(template.done),
        metrics=jax.tree.map(zeros, template.metrics),
    )
