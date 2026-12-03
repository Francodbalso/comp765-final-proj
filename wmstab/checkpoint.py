"""Saving and loading training runs (config, agent states for all seeds, replay buffer).

Run directory layout:
  config.json                 full TrainConfig
  checkpoints/agent_{step}.msgpack   agent state, leading axis = seed
  buffer_{step}.npz           replay buffer, leading axis = seed
"""

from __future__ import annotations

import dataclasses
import json
import typing
from pathlib import Path

import jax
from flax import serialization

from wmstab.agents import make_agent
from wmstab.buffer import buffer_load
from wmstab.config import TrainConfig


def save_config(cfg: TrainConfig, run_dir: Path) -> None:
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))


def _from_dict(cls, data):
    """Rebuild a (nested, frozen) dataclass from `dataclasses.asdict` output."""
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        v, t = data[f.name], hints[f.name]
        if dataclasses.is_dataclass(t):
            v = _from_dict(t, v)
        elif isinstance(v, list):
            v = tuple(v)
        kwargs[f.name] = v
    return cls(**kwargs)


def load_config(run_dir) -> TrainConfig:
    return _from_dict(TrainConfig, json.loads((Path(run_dir) / "config.json").read_text()))


def save_agent(agent_state, run_dir: Path, step: int) -> Path:
    path = run_dir / "checkpoints" / f"agent_{step}.msgpack"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(jax.device_get(agent_state)))
    return path


def available_checkpoints(run_dir) -> list[int]:
    files = (Path(run_dir) / "checkpoints").glob("agent_*.msgpack")
    return sorted(int(p.stem.split("_")[1]) for p in files)


def latest_buffer(run_dir) -> Path | None:
    """Path of the run's last saved replay buffer (`buffer_<step>.npz`), or None."""
    buffers = sorted(Path(run_dir).glob("buffer_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    return buffers[-1] if buffers else None


def load_agent_states(run_dir, step: int | None, template):
    """Agent states of every seed at checkpoint `step` (None: latest), shaped like `template`."""
    run_dir = Path(run_dir)
    step = step if step is not None else available_checkpoints(run_dir)[-1]
    states = serialization.from_bytes(
        template, (run_dir / "checkpoints" / f"agent_{step}.msgpack").read_bytes()
    )
    for got, want in zip(jax.tree.leaves(states), jax.tree.leaves(template)):
        if got.shape != want.shape:
            raise ValueError(f"checkpoint {run_dir}/agent_{step} has a leaf of shape {got.shape}, "
                             f"expected {want.shape} (different seeds or network sizes?)")
    return states


def load_run(run_dir, step: int | None = None, load_buffer: bool = True):
    """Load a run. Returns (cfg, agent, agent_states[num_seeds], buffer or None).

    `step=None` loads the latest checkpoint. The buffer is the one saved at the end of
    training (the only one saved), regardless of `step`.
    """
    run_dir = Path(run_dir)
    cfg = load_config(run_dir)

    from wmstab.envs import make_base_env  # local import: building envs is slow-ish

    env = make_base_env(cfg.env)
    agent = make_agent(cfg.algo, cfg.agent_config, env.action_size)
    keys = jax.random.split(jax.random.PRNGKey(0), cfg.num_seeds)
    template = jax.vmap(lambda k: agent.init(k, env.observation_size))(keys)
    states = load_agent_states(run_dir, step, template)

    buffer = None
    path = latest_buffer(run_dir) if load_buffer else None
    if path is not None:
        buffer = buffer_load(path)
    return cfg, agent, states, buffer
