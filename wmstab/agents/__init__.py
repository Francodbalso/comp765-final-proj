from wmstab.agents.base import Agent, Batch
from wmstab.agents.sac import SAC, SACState
from wmstab.agents.td3 import TD3, TD3State


def make_agent(algo: str, cfg, action_dim: int) -> Agent:
    if algo == "td3":
        return TD3(cfg, action_dim)
    if algo == "sac":
        return SAC(cfg, action_dim)
    raise ValueError(f"Unknown algo {algo!r}")


__all__ = ["Agent", "Batch", "SAC", "SACState", "TD3", "TD3State", "make_agent"]
