"""Typed configuration dataclasses (parsed from the CLI with tyro)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple


@dataclass(frozen=True)
class PhysicsConfig:
    """Multiplicative perturbations of the simulator's physical parameters.

    The default (all 1.0) is the nominal "sim". The "real" system is the same
    environment with some of these scales changed.
    """

    mass_scale: float = 1.0
    """Scales every body's mass (and rotational inertia, so density is uniform)."""
    friction_scale: float = 1.0
    """Scales the sliding friction coefficient of every geom."""
    actuator_scale: float = 1.0
    """Scales actuator gear, i.e. the torque produced for a given action."""
    gravity_scale: float = 1.0

    def is_nominal(self) -> bool:
        return all(getattr(self, f.name) == 1.0 for f in dataclasses.fields(self))


@dataclass(frozen=True)
class EnvConfig:
    name: Literal["hopper", "walker2d", "halfcheetah", "ant"] = "hopper"
    backend: Literal["generalized", "mjx", "positional", "spring"] = "generalized"
    """Brax physics backend. Only `generalized` and `mjx` support physics perturbations."""
    episode_length: int = 1000
    reset_noise_scale: Optional[float] = None
    """Initial-state noise for training episodes. None keeps the Brax default."""
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)


@dataclass(frozen=True)
class TD3Config:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    adam_eps: float = 1e-8
    hidden_dims: Tuple[int, ...] = (256, 256)
    discount: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    """Actor and target networks are updated every `policy_delay` critic updates."""
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1


@dataclass(frozen=True)
class SACConfig:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    adam_eps: float = 1e-8
    hidden_dims: Tuple[int, ...] = (256, 256)
    discount: float = 0.99
    tau: float = 0.005
    init_temperature: float = 1.0
    target_entropy: Optional[float] = None
    """None uses -action_dim / 2 (the jaxrl default used by the paper)."""


@dataclass(frozen=True)
class WandbConfig:
    project: str = "comp765-wm-stability"
    entity: Optional[str] = None
    mode: Literal["online", "offline", "disabled"] = "online"
    """Use `offline` on compute nodes without internet; `wandb sync` afterwards."""
    group: Optional[str] = None
    name: Optional[str] = None
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    algo: Literal["td3", "sac"] = "td3"
    td3: TD3Config = field(default_factory=TD3Config)
    sac: SACConfig = field(default_factory=SACConfig)

    seed: int = 0
    num_seeds: int = 1
    """Independent seeds trained in parallel (vmapped) inside one process."""
    total_steps: int = 1_000_000
    """Environment steps per seed."""
    start_training: int = 10_000
    """Uniform-random actions (and no updates) for this many initial steps."""
    batch_size: int = 256
    buffer_capacity: int = 1_000_000
    store_sim_state: bool = True
    """Also store simulator (q, qd) in the buffer so rollouts can restart from buffer states."""

    log_interval: int = 1_000
    """Steps per jitted chunk; training metrics are averaged and logged at this cadence."""
    eval_interval: int = 10_000
    eval_episodes: int = 10
    checkpoint_steps: Tuple[int, ...] = (
        50_000, 150_000, 250_000, 350_000, 450_000,
        550_000, 650_000, 750_000, 850_000, 950_000,
    )
    """Steps at which to save agent state (the final step is always saved)."""
    save_buffer: bool = True
    """Save the replay buffer at the end of training (needed to fit the world model)."""

    out_dir: str = "runs"
    run_name: Optional[str] = None
    """Defaults to `{env}_{algo}_s{seed}_{timestamp}`."""
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def agent_config(self):
        return self.td3 if self.algo == "td3" else self.sac

    def validate(self) -> None:
        li = self.log_interval
        for name in ("start_training", "eval_interval", "total_steps"):
            if getattr(self, name) % li:
                raise ValueError(f"{name} must be a multiple of log_interval ({li})")
        bad = [s for s in self.checkpoint_steps if s % li]
        if bad:
            raise ValueError(f"checkpoint_steps {bad} must be multiples of log_interval ({li})")
        if self.buffer_capacity < self.batch_size:
            raise ValueError("buffer_capacity must be >= batch_size")
        if self.start_training < self.batch_size:
            raise ValueError("start_training must be >= batch_size so the first update has data")
