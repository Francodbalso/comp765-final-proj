"""Measure end-to-end training throughput (env steps + updates) per backend / seed count.

Run this once on the cluster GPU to choose the physics backend and how many seeds to
vmap per job:
  python scripts/benchmark.py --envs hopper walker2d --backends generalized mjx --num-seeds 1 5 10
"""

from __future__ import annotations

import dataclasses
import time
from typing import Tuple

import jax
import tyro

from wmstab.config import EnvConfig, TrainConfig, WandbConfig
from wmstab.trainer import Trainer


@dataclasses.dataclass
class Args:
    envs: Tuple[str, ...] = ("hopper", "walker2d")
    backends: Tuple[str, ...] = ("generalized", "mjx")
    algo: str = "td3"
    num_seeds: Tuple[int, ...] = (1, 5, 10)
    chunk: int = 1000
    timed_chunks: int = 3
    out_dir: str = "/tmp/wmstab_benchmark"


def main(args: Args) -> None:
    print(f"devices: {jax.devices()}")
    print(f"{'env':10s} {'backend':12s} {'seeds':>5s} {'compile s':>10s} {'steps/s/seed':>13s} {'total steps/s':>14s}")
    for env in args.envs:
        for backend in args.backends:
            for n in args.num_seeds:
                cfg = TrainConfig(
                    env=EnvConfig(name=env, backend=backend), algo=args.algo, num_seeds=n,
                    total_steps=args.chunk * (2 + args.timed_chunks), start_training=args.chunk,
                    log_interval=args.chunk, eval_interval=10 * args.chunk * (2 + args.timed_chunks),
                    buffer_capacity=100_000, checkpoint_steps=(), save_buffer=False,
                    out_dir=args.out_dir, run_name=f"bench_{env}_{backend}_{n}",
                    wandb=WandbConfig(mode="disabled"),
                )
                cfg = dataclasses.replace(cfg, eval_interval=cfg.total_steps * 10)
                tr = Trainer(cfg)
                tr.train_steps(args.chunk)                    # random-action collection
                t0 = time.time()
                tr.train_steps(args.chunk)                    # first training chunk (compiles)
                jax.block_until_ready(tr.carry)
                compile_s = time.time() - t0
                t0 = time.time()
                tr.train_steps(args.chunk * args.timed_chunks)
                jax.block_until_ready(tr.carry)
                sps = args.chunk * args.timed_chunks / (time.time() - t0)
                print(f"{env:10s} {backend:12s} {n:5d} {compile_s:10.1f} {sps:13.0f} {sps * n:14.0f}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
