"""Thin wandb wrapper that understands per-seed (vmapped) metrics."""

from __future__ import annotations

import dataclasses
from typing import Mapping

import numpy as np

from wmstab.config import WandbConfig


class Logger:
    def __init__(self, cfg: WandbConfig, run_name: str, config: Mapping, run_dir: str):
        self.enabled = cfg.mode != "disabled"
        self.run = None
        if self.enabled:
            import wandb

            self.run = wandb.init(
                project=cfg.project, entity=cfg.entity, mode=cfg.mode, group=cfg.group,
                name=run_name, tags=list(cfg.tags), config=dict(config), dir=run_dir,
            )

    def log_seeds(self, metrics: Mapping[str, np.ndarray], step: int, prefix: str = "") -> dict:
        """Log [num_seeds]-shaped metrics: seed mean/min/max plus each seed separately."""
        out = {}
        for k, v in metrics.items():
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            name = f"{prefix}{k}"
            finite = v[np.isfinite(v)]
            if finite.size:
                out[f"{name}/mean"] = float(finite.mean())
                if v.size > 1:
                    out[f"{name}/min"] = float(finite.min())
                    out[f"{name}/max"] = float(finite.max())
            if v.size > 1:
                for i, x in enumerate(v):
                    out[f"{name}/seed{i}"] = float(x)
        self.log(out, step)
        return out

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        if self.run is not None:
            self.run.log(dict(metrics), step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def config_to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)
