"""Functional, on-device replay buffer (one per seed; vmap over seeds).

Besides the usual transition fields it can store the simulator coordinates (q, qd) of
the state each observation came from. That lets later code restart true-simulator
rollouts from replay-buffer states, e.g. to compare world-model rollouts against
ground truth from the same start states.
"""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from wmstab.agents.base import Batch


@struct.dataclass
class ReplayBuffer:
    obs: jax.Array          # [C, obs_dim]
    action: jax.Array       # [C, act_dim]
    reward: jax.Array       # [C]
    mask: jax.Array         # [C] 0 at true terminations
    next_obs: jax.Array     # [C, obs_dim]
    done: jax.Array         # [C] 1 where the episode ended (termination or time limit)
    q: jax.Array            # [C, nq]  (nq = 0 when sim state is not stored)
    qd: jax.Array           # [C, nqd]
    ptr: jax.Array          # next write index
    size: jax.Array         # number of valid entries

    @property
    def capacity(self) -> int:
        return self.reward.shape[-1]


def buffer_init(capacity: int, obs_dim: int, act_dim: int, nq: int = 0, nqd: int = 0) -> ReplayBuffer:
    z = lambda *shape: jnp.zeros((capacity, *shape), jnp.float32)
    return ReplayBuffer(
        obs=z(obs_dim), action=z(act_dim), reward=z(), mask=z(), next_obs=z(obs_dim), done=z(),
        q=z(nq), qd=z(nqd), ptr=jnp.int32(0), size=jnp.int32(0),
    )


def buffer_add(buf: ReplayBuffer, tr: Dict[str, jax.Array]) -> ReplayBuffer:
    """Insert one transition. `tr` keys match the ReplayBuffer array fields."""
    i = buf.ptr
    fields = {k: getattr(buf, k).at[i].set(v) for k, v in tr.items()}
    return buf.replace(
        **fields,
        ptr=(i + 1) % buf.capacity,
        size=jnp.minimum(buf.size + 1, buf.capacity),
    )


def _gather(buf: ReplayBuffer, idx: jax.Array) -> Batch:
    return Batch(
        obs=buf.obs[idx], action=buf.action[idx], reward=buf.reward[idx],
        mask=buf.mask[idx], next_obs=buf.next_obs[idx],
    )


def buffer_sample(buf: ReplayBuffer, key: jax.Array, batch_size: int) -> Batch:
    return _gather(buf, jax.random.randint(key, (batch_size,), 0, buf.size))


def buffer_sample_recent(buf: ReplayBuffer, key: jax.Array, batch_size: int, window: int,
                         fraction: float) -> Batch:
    """Minibatch biased toward recent data: round(fraction * batch_size) transitions are
    drawn uniformly from the `window` newest ones, the rest uniformly from the whole buffer
    (so recent transitions can appear in both parts)."""
    n_recent = int(round(fraction * batch_size))
    k_all, k_recent = jax.random.split(key)
    anywhere = jax.random.randint(k_all, (batch_size - n_recent,), 0, buf.size)
    age = jax.random.randint(k_recent, (n_recent,), 0, jnp.minimum(window, buf.size))
    recent = (buf.ptr - 1 - age) % buf.capacity     # ptr is the next write slot of the ring
    return _gather(buf, jnp.concatenate([anywhere, recent]))


_ARRAY_FIELDS = ("obs", "action", "reward", "mask", "next_obs", "done", "q", "qd")


def buffer_save(buf: ReplayBuffer, path) -> None:
    """Save a (possibly seed-batched) buffer, keeping only the filled entries.

    Entries are written in insertion order (oldest first), so a full ring buffer is
    unrolled and the saved arrays have `ptr == size` semantics.
    """
    size = int(np.max(jax.device_get(buf.size)))
    ptr = int(np.max(jax.device_get(buf.ptr)))
    cap = buf.capacity

    # Transfer one field at a time and only copy when the ring buffer has wrapped, so peak
    # host memory stays near one copy of the buffer (20 seeds x 1M steps is several GB).
    arrays = {}
    for k in _ARRAY_FIELDS:
        axis = -1 if k in ("reward", "mask", "done") else -2
        x = np.asarray(jax.device_get(getattr(buf, k)))
        if size < cap:
            x = x[..., :size] if axis == -1 else x[..., :size, :]   # view, no copy
        elif ptr != 0:
            x = np.roll(x, -ptr, axis=axis)                          # oldest entry first
        arrays[k] = x
    np.savez(path, size=size, **arrays)


def buffer_load(path, capacity: int | None = None, sim_state: bool = True) -> ReplayBuffer:
    """Load a buffer saved by `buffer_save` (seed axis preserved if present).

    `sim_state=False` skips the stored simulator (q, qd), leaving them zero-width. Sampling
    minibatches and fitting world models do not need them, and they are a large share of a
    20-seed buffer.
    """
    data = np.load(path)
    size = int(data["size"])
    capacity = capacity or size
    if capacity < size:
        raise ValueError(f"capacity {capacity} < stored size {size}")

    def pad(x, time_axis):
        if capacity == size:
            return jnp.asarray(x)
        width = [(0, 0)] * x.ndim
        width[time_axis] = (0, capacity - size)
        return jnp.asarray(np.pad(x, width))

    keys = _ARRAY_FIELDS if sim_state else tuple(k for k in _ARRAY_FIELDS if k not in ("q", "qd"))
    fields = {k: pad(data[k], -1 if k in ("reward", "mask", "done") else -2) for k in keys}
    if not sim_state:
        empty = jnp.zeros((*data["reward"].shape[:-1], capacity, 0), jnp.float32)
        fields.update(q=empty, qd=empty)
    lead = data["reward"].shape[:-1]  # seed axis, if any
    ptr = jnp.full(lead, size % capacity, jnp.int32)
    return ReplayBuffer(**fields, ptr=ptr, size=jnp.full(lead, size, jnp.int32))
