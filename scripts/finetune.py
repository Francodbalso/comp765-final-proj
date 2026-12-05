"""Fine-tune trained agents on the "real" system (perturbed physics), optionally with Algorithm 1.

Every seed of the source run (`init_from`) is fine-tuned independently, starting from its
checkpoint (networks and optimizer states). The env (name, backend, episode length, reset
noise), algorithm, network sizes, batch size and seeds come from the source run. Only the
physics, the budget and the stabilization method are set here.

Setup (see README "Fine-tuning on the real system"):
  * empty replay buffer, filled only with real transitions;
  * `start_training` warmup steps collected with the agent's exploration policy (not uniform
    random actions), without updates, so the first updates see more than a few minibatches;
  * then standard TD3/SAC training for the remaining `total_steps - start_training` steps;
  * optionally Algorithm 1 (post-update-CVaR rejection) every `rejection.interval` updates.

Examples (real systems chosen in the README):
  # 1. direct fine-tuning
  python scripts/finetune.py results/hopper_td3_s0 --physics.mass-scale 1.2
  # 3. Algorithm 1 with oracle rollouts in the real system
  python scripts/finetune.py results/hopper_td3_s0 --physics.mass-scale 1.2 \
      --rejection.enabled --rejection.rollouts real
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import tyro

from wmstab.checkpoint import load_config
from wmstab.config import PhysicsConfig, RejectionConfig, TrainConfig, WandbConfig
from wmstab.trainer import Trainer


@dataclasses.dataclass
class FinetuneArgs:
    init_from: tyro.conf.Positional[str]
    """Source run directory (trained in sim); every seed starts from its checkpoint."""
    init_step: Optional[int] = None
    """Checkpoint step to start from. None: the latest (final) one."""
    physics: PhysicsConfig = dataclasses.field(default_factory=PhysicsConfig)
    """The real system. README choice: mass-scale 1.2 (hopper), 1.3 (walker2d)."""
    total_steps: int = 100_000
    """Real environment steps per seed, including the warmup."""
    start_training: int = 5_000
    """Warmup: real steps collected with the exploration policy before the first update."""
    log_interval: int = 1_000
    """Steps between train/* logs. Independent of rejection.interval (see TrainConfig.chunk_length)."""
    eval_interval: int = 2_000
    eval_episodes: int = 10
    checkpoint_steps: Tuple[int, ...] = (25_000, 50_000, 75_000)
    """Steps at which to save agents (the final step is always saved)."""
    save_buffer: bool = True
    rejection: RejectionConfig = dataclasses.field(default_factory=RejectionConfig)
    seed: Optional[int] = None
    """Base seed for env/exploration randomness. None: the source run's seed."""
    out_dir: str = "results"
    run_name: Optional[str] = None
    """Default: `<source>_ft-<method>_<timestamp>`."""
    wandb: WandbConfig = dataclasses.field(default_factory=WandbConfig)


def method_tag(rc: RejectionConfig) -> str:
    if not rc.enabled:
        return "direct"
    model = rc.rollouts + (f"ft{rc.wm_finetune_steps}" if rc.wm_finetune_steps else "")
    return f"alg1-{model}-{rc.perturbation}-K{rc.interval}"


def finetune_config(args: FinetuneArgs) -> TrainConfig:
    src = load_config(args.init_from)
    if args.physics.is_nominal():
        print("[finetune] WARNING: physics is nominal, i.e. fine-tuning in the sim", flush=True)
    tag = method_tag(args.rejection)
    src_name = Path(args.init_from).name
    run_name = args.run_name or f"{src_name}_ft-{tag}_{datetime.now():%Y%m%d-%H%M%S}"
    wandb = args.wandb
    if wandb.group is None:
        wandb = dataclasses.replace(wandb, group=f"{src.env.name}_finetune")
    wandb = dataclasses.replace(wandb, tags=tuple(wandb.tags) + ("finetune", tag))
    return dataclasses.replace(
        src,
        env=dataclasses.replace(src.env, physics=args.physics),
        seed=src.seed if args.seed is None else args.seed,
        total_steps=args.total_steps,
        start_training=args.start_training,
        buffer_capacity=args.total_steps,   # keep every real transition
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        checkpoint_steps=tuple(s for s in args.checkpoint_steps if s < args.total_steps),
        save_buffer=args.save_buffer,
        init_from=str(args.init_from),
        init_step=args.init_step,
        warmup_actions="policy",
        rejection=args.rejection,
        out_dir=args.out_dir,
        run_name=run_name,
        wandb=wandb,
    )


def main(args: FinetuneArgs) -> None:
    cfg = finetune_config(args)
    print(f"[finetune] {cfg.env.name} from {cfg.init_from} | physics {cfg.env.physics} | "
          f"{method_tag(cfg.rejection)} | {cfg.total_steps} steps", flush=True)
    Trainer(cfg).run()


if __name__ == "__main__":
    main(tyro.cli(FinetuneArgs))
