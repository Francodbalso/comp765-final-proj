"""Train TD3 or SAC from scratch on a Brax system, optionally with Algorithm 1.

Examples:
  # 1M steps of TD3 on hopper, 5 seeds vmapped in one process
  python scripts/train.py --algo td3 --env.name hopper --num-seeds 5

  # SAC on walker2d with the MJX backend
  python scripts/train.py --algo sac --env.name walker2d --env.backend mjx

  # Train directly on a perturbed system (heavier bodies, weaker motors)
  python scripts/train.py --env.physics.mass-scale 1.3 --env.physics.actuator-scale 0.8

  # Phase 2: Algorithm 1 every 500 updates, rollouts in the true env (oracle)
  python scripts/train.py --total-steps 200000 --rejection.enabled --rejection.interval 500 \
      --rejection.rollouts real

  # Phase 2: Algorithm 1 with a world model learned in the run (fit on all data 20k steps
  # after the warmup, then fine-tuned before each check, every 500 steps)
  python scripts/train.py --total-steps 200000 --rejection.enabled --rejection.interval 500 \
      --rejection.rollouts wm --rejection.wm-init scratch --rejection.wm-finetune-steps 1000 \
      --rejection.first-check-delay 20000

  # Quick CPU smoke test without wandb
  python scripts/train.py --total-steps 4000 --start-training 2000 --log-interval 1000 \
      --eval-interval 2000 --buffer-capacity 10000 --eval-episodes 2 --wandb.mode disabled

Run names default to `{env}_{algo}[_{alg1 tag}]_s{seed}_{time}[_j{slurm job}]`, and the
wandb run is tagged with the method (`baseline` or the Algorithm 1 tag).

Run `python scripts/train.py --help` for every option.
"""

import dataclasses

import tyro

from wmstab.config import TrainConfig
from wmstab.trainer import Trainer


def with_method_tag(cfg: TrainConfig) -> TrainConfig:
    tag = cfg.rejection.method_tag() or "baseline"
    if tag in cfg.wandb.tags:
        return cfg
    return dataclasses.replace(cfg, wandb=dataclasses.replace(cfg.wandb, tags=(*cfg.wandb.tags, tag)))


def main(cfg: TrainConfig) -> None:
    Trainer(with_method_tag(cfg)).run()


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
