"""Train TD3 or SAC on the (nominal or perturbed) Brax system.

Examples:
  # 1M steps of TD3 on hopper, 5 seeds vmapped in one process
  python scripts/train.py --algo td3 --env.name hopper --num-seeds 5

  # SAC on walker2d with the MJX backend
  python scripts/train.py --algo sac --env.name walker2d --env.backend mjx

  # Train directly on a perturbed system (heavier bodies, weaker motors)
  python scripts/train.py --env.physics.mass-scale 1.3 --env.physics.actuator-scale 0.8

  # Quick CPU smoke test without wandb
  python scripts/train.py --total-steps 4000 --start-training 2000 --log-interval 1000 \
      --eval-interval 2000 --buffer-capacity 10000 --eval-episodes 2 --wandb.mode disabled

Run `python scripts/train.py --help` for every option.
"""

import tyro

from wmstab.config import TrainConfig
from wmstab.trainer import Trainer


def main(cfg: TrainConfig) -> None:
    Trainer(cfg).run()


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
