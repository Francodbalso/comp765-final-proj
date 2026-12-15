"""Typed configuration dataclasses (parsed from the CLI with tyro)."""

from __future__ import annotations

import dataclasses
import math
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
class WorldModelConfig:
    """Ensemble dynamics model, following MBPO (Janner et al., 2019) where the paper is silent.

    Each member is an MLP predicting the normalized (next_obs - obs, reward) from the
    normalized (obs, action), trained with MSE. Rollouts use the ensemble mean, so they are
    deterministic like the simulator. Terminations use the env's known rule on the
    predicted observation (`world_model.TERMINATION`), as MBPO does.
    """

    ensemble_size: int = 5
    hidden_dims: Tuple[int, ...] = (200, 200, 200, 200)
    lr: float = 1e-3
    batch_size: int = 256
    """Minibatch size per ensemble member (each member draws its own minibatches)."""
    train_steps: int = 100_000
    """Gradient steps when pretraining on a full replay buffer."""
    holdout: int = 5_000
    """Transitions per seed held out to measure generalization during pretraining."""


@dataclass(frozen=True)
class RejectionConfig:
    """Algorithm 1 of Rahn et al. (2023), "post-update-CVaR rejection", every `interval` updates.

    The last accepted agent is the *anchor*. Every `interval` updates the alpha-CVaR of the
    post-update return distribution at the current agent is compared with that at the
    anchor. The updates are kept if CVaR_current >= (1 - tolerance) * CVaR_anchor (the
    current agent becomes the anchor); otherwise the agent reverts to the anchor. With
    `interval=1` this is exactly the paper's algorithm. Defaults follow the paper wherever it
    gives a value.
    """

    enabled: bool = False
    interval: int = 1_000
    """K: updates between checks. The paper checks every update (K=1), which costs
    2 x num_samples x horizon rollout steps per update. Any K >= 1 works: training then runs
    in jitted chunks of gcd(K, log_interval) steps, and logging stays every log_interval."""
    num_samples: int = 1_000
    """N: post-update samples per distribution (paper: 1000)."""
    cvar_alpha: float = 0.1
    """CVaR level (paper: 0.1)."""
    tolerance: float = 0.0
    """delta in the acceptance test (paper's code: 0)."""
    perturbation: Literal["real_buffer", "sim_buffer", "gaussian"] = "real_buffer"
    """How neighbors are sampled. `real_buffer`: one actor-only update on a minibatch from
    this run's own replay buffer (the paper). `sim_buffer`: the same, with minibatches from
    the buffer of the run the agent was initialized from. `gaussian`: actor params plus
    isotropic Gaussian noise (paper Sec. 4.1 / App. A.3)."""
    perturbation_std: float = 3e-4
    """Std of the Gaussian parameter noise (paper: 3e-4, added to every actor parameter)."""
    perturbation_batch_size: Optional[int] = None
    """Minibatch size of the sampled updates. None uses the training batch size (paper: 256)."""
    rollouts: Literal["real", "sim", "wm"] = "real"
    """Where post-update returns are measured, always from the reference start state s_I.
    `real`: the training env (an oracle when fine-tuning). `sim`: the nominal-physics
    simulator. `wm`: a learned world model."""
    horizon: Optional[int] = None
    """Rollout length. None uses the episode length (paper: 1000)."""
    revert_critic: bool = True
    """On rejection also revert critic (+ targets, optimizer, temperature) along with the actor.
    The paper reverts all networks. Replay data is never discarded (unlike the paper's code),
    because real transitions are the expensive resource here."""
    sim_buffer: Optional[str] = None
    """Buffer file for `perturbation=sim_buffer`. None: latest buffer_*.npz in `init_from`."""
    wm_init: Literal["load", "scratch"] = "load"
    """Where the `rollouts=wm` model comes from. `load`: a pretrained model (`world_model`).
    `scratch`: no pretraining. A new model is fit on everything this run has collected when
    `first_check_delay` ends (`wm.train_steps` steps), then fine-tuned online before each
    check (`wm_finetune_steps`)."""
    world_model: Optional[str] = None
    """World-model directory for `wm_init=load`. None: `<init_from>/world_model`."""
    wm: WorldModelConfig = field(default_factory=lambda: WorldModelConfig(train_steps=15_000))
    """Architecture and initial fit of a `wm_init=scratch` model. `train_steps` is the
    length of the initial fit (uniform minibatches from the whole buffer); `holdout` is
    unused. A loaded model keeps its own architecture."""
    wm_finetune_steps: int = 0
    """World-model gradient steps on this run's replay buffer before each check (0 = frozen)."""
    wm_finetune_lr: Optional[float] = None
    """None: 1e-4 for a loaded (pretrained) model, `wm.lr` for a scratch model."""
    wm_refit_normalizer: Optional[bool] = None
    """Refit the model's normalization statistics on the whole current buffer before each
    fine-tune. The first and last layers are adjusted so the refit itself does not change
    any prediction. None: on for a scratch model, off for a loaded one (phase 1 behavior)."""
    wm_recent_sampling: bool = False
    """Bias online fine-tuning toward recent data: `wm_recent_fraction` of every minibatch
    comes from the `wm_recent_window` newest transitions, the rest uniformly from the whole
    buffer. The initial fit of a scratch model always samples uniformly."""
    wm_recent_window: int = 10_000
    wm_recent_fraction: float = 0.5
    first_check_delay: int = 0
    """Env steps after the warmup before Algorithm 1 starts; a multiple of K. During the delay
    nothing is checked or fine-tuned, and every update is kept. At its end the anchor is set
    to the current agent and a scratch world model is fit on all data so far. The first check
    is K updates later. 0: all of this happens when the warmup ends. With other rollout
    models it only delays the checks, so an oracle run can be matched to a WM run."""
    seed_batch: int = 2
    """Seeds whose 2N+1 rollouts run in parallel during a check. Lower it on GPU OOM."""
    rollout_chunk: Optional[int] = None
    """Policies rolled out in parallel per seed. None: all 2N+1 at once."""

    def method_tag(self) -> Optional[str]:
        """Short name of the Algorithm 1 variant for run names and wandb tags (None if off)."""
        if not self.enabled:
            return None
        model = self.rollouts
        if self.rollouts == "wm" and self.wm_init == "scratch":
            model += "scratch"
        if self.wm_finetune_steps:
            model += f"ft{self.wm_finetune_steps}"
        if self.rollouts == "wm" and self.wm_recent_sampling:
            model += "rec"
        tag = f"alg1-{model}-{self.perturbation}-K{self.interval}"
        return tag + (f"-delay{self.first_check_delay}" if self.first_check_delay else "")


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
        450_000, 550_000, 650_000, 750_000, 850_000, 950_000,
    )
    """Steps at which to save agent state (the final step is always saved)."""
    save_buffer: bool = True
    """Save the replay buffer at the end of training (needed to fit the world model)."""

    init_from: Optional[str] = None
    """Run directory whose checkpoint initializes every seed's agent (fine-tuning). Must have
    the same algo, network sizes and number of seeds."""
    init_step: Optional[int] = None
    """Checkpoint step of `init_from` to load. None: the latest."""
    warmup_actions: Literal["random", "policy"] = "random"
    """Actions during the first `start_training` steps (no updates): uniform random, or the
    agent's exploration policy (fine-tuning from a trained agent)."""
    rejection: RejectionConfig = field(default_factory=RejectionConfig)

    out_dir: str = "results"
    run_name: Optional[str] = None
    """Defaults to `{env}_{algo}_s{seed}_{timestamp}`."""
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def agent_config(self):
        return self.td3 if self.algo == "td3" else self.sac

    @property
    def chunk_length(self) -> int:
        """Env steps per jitted training chunk: Python (logging, Algorithm 1 checks, evals)
        only runs between chunks, so it divides log_interval and the rejection interval."""
        if self.rejection.enabled:
            return math.gcd(self.log_interval, self.rejection.interval)
        return self.log_interval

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
        rej = self.rejection
        if rej.enabled:
            if rej.interval < 1:
                raise ValueError("rejection.interval must be >= 1")
            if rej.first_check_delay < 0 or rej.first_check_delay % rej.interval:
                raise ValueError("rejection.first_check_delay must be a non-negative multiple "
                                 f"of rejection.interval ({rej.interval})")
            if rej.wm_recent_sampling and not (
                    rej.wm_recent_window >= 1 and 0.0 < rej.wm_recent_fraction <= 1.0):
                raise ValueError("rejection.wm_recent_sampling needs wm_recent_window >= 1 and "
                                 "0 < wm_recent_fraction <= 1")
            if rej.wm_init == "scratch":
                if rej.rollouts != "wm":
                    raise ValueError("rejection.wm_init='scratch' needs rejection.rollouts='wm'")
                if rej.world_model is not None:
                    raise ValueError("rejection.world_model is only used with wm_init='load'")
            needs_source = (rej.perturbation == "sim_buffer" and rej.sim_buffer is None) or (
                rej.rollouts == "wm" and rej.wm_init == "load" and rej.world_model is None)
            if needs_source and self.init_from is None:
                raise ValueError("rejection needs a sim buffer / world model path: set it "
                                 "explicitly, set init_from to the source run, or use "
                                 "rejection.wm_init='scratch'")
            if rej.wm_finetune_steps and rej.rollouts != "wm":
                raise ValueError("rejection.wm_finetune_steps needs rejection.rollouts='wm'")
