"""Tests of phase 2: Algorithm 1 during training from scratch, with a world model learned in
the run (one fit when the first-check delay ends, then online fine-tuning with normalizer
refits and optional recent-biased sampling)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from wmstab.buffer import buffer_add, buffer_init, buffer_sample_recent
from wmstab.checkpoint import load_run
from wmstab.config import EnvConfig, RejectionConfig, TrainConfig, WandbConfig, WorldModelConfig
from wmstab.trainer import Trainer
from wmstab.world_model import Normalizer, WorldModel, load_world_model


def _cfg(tmp_path, algo="td3", **rejection):
    rc = dict(enabled=True, interval=100, num_samples=4, horizon=30, rollouts="wm",
              wm_init="scratch", wm=WorldModelConfig(ensemble_size=2, hidden_dims=(32, 32),
                                                     train_steps=50),
              wm_finetune_steps=10)
    rc.update(rejection)
    return TrainConfig(
        env=EnvConfig(name="hopper"), algo=algo, num_seeds=2, total_steps=600,
        start_training=200, log_interval=100, eval_interval=600, eval_episodes=1,
        buffer_capacity=1000, batch_size=32, checkpoint_steps=(), out_dir=str(tmp_path),
        run_name="run", rejection=RejectionConfig(**rc), wandb=WandbConfig(mode="disabled"))


def test_renormalize_preserves_predictions():
    model = WorldModel(WorldModelConfig(ensemble_size=3, hidden_dims=(16, 16)), 5, 2, "hopper")
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    rand = lambda k, n, lo=0.0: lo + jax.random.uniform(k, (n,), minval=0.5, maxval=2.0)
    norm = Normalizer(rand(keys[0], 7) - 1.0, rand(keys[1], 7), rand(keys[2], 6) - 1.0, rand(keys[3], 6))
    new = Normalizer(rand(keys[4], 7) - 1.0, rand(keys[5], 7), rand(keys[6], 6) - 1.0, rand(keys[7], 6))
    state = model.init(jax.random.PRNGKey(1), norm)
    obs = jax.random.normal(jax.random.PRNGKey(2), (64, 5))
    act = jax.random.uniform(jax.random.PRNGKey(3), (64, 2), minval=-1.0, maxval=1.0)
    before = model.predict(state, obs, act)
    moved = model.renormalize(state, new)
    after = model.predict(moved, obs, act)
    assert moved.norm is new
    for a, b in zip(before, after):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("algo,delay,recent", [("td3", 200, False), ("sac", 0, True)])
def test_scratch_world_model_schedule(tmp_path, algo, delay, recent):
    """No checks during the delay; at its end one fit on all data; then a check every K."""
    cfg = _cfg(tmp_path, algo, first_check_delay=delay, wm_recent_sampling=recent,
               wm_recent_window=100)
    tr = Trainer(cfg)
    rej = tr.rejection
    assert rej.wm is None and rej.refit           # nothing fit yet; scratch refits by default
    events = []
    for name in ("pretrain", "check"):
        fn = getattr(rej, name)
        setattr(rej, name, lambda t, s, fn=fn, name=name: (events.append((name, s)), fn(t, s))[1])

    fit_step = cfg.start_training + delay
    tr.train_steps(fit_step)
    assert events == [("pretrain", fit_step)]
    fitted = jax.device_get(rej.wm)
    assert np.all(np.isfinite(jax.tree.leaves(fitted)[0]))
    # The fit used everything collected so far: its normalizer equals the buffer statistics.
    assert int(tr.carry.buffer.size[0]) == fit_step
    np.testing.assert_allclose(np.asarray(fitted.norm.in_mean),
                               np.asarray(rej._fit_norm(tr.carry.buffer).in_mean), rtol=1e-5)
    # Every update during the delay was kept: the anchor is the current agent.
    for a, b in zip(jax.tree.leaves(tr.carry.agent), jax.tree.leaves(rej.anchor)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    tr.train_steps(cfg.total_steps - fit_step)
    assert events[1:] == [("check", s) for s in range(fit_step + 100, 601, 100)]
    assert rej.checks == len(range(fit_step + 100, 601, 100))

    # Fine-tuned online, and the normalizer was refit on the grown buffer.
    after = jax.device_get(rej.wm)
    assert any(not np.array_equal(a, b) for a, b in
               zip(jax.tree.leaves(fitted.params), jax.tree.leaves(after.params)))
    assert not np.allclose(np.asarray(fitted.norm.in_mean), np.asarray(after.norm.in_mean))

    rej.finish(tr)
    model, states, info = load_world_model(Path(cfg.out_dir) / cfg.run_name / "world_model")
    assert info["num_seeds"] == 2 and info["source_buffer"] == "online"
    for a, b in zip(jax.tree.leaves(after), jax.tree.leaves(states)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert load_run(Path(cfg.out_dir) / cfg.run_name, load_buffer=False)[0] == cfg


def _filled_buffer(capacity, n):
    """Buffer whose transition i (in insertion order) has reward i."""
    buf = buffer_init(capacity, 1, 1)
    add = jax.jit(lambda b, i: buffer_add(b, dict(obs=jnp.zeros(1), action=jnp.zeros(1),
                                                  reward=i, mask=1.0, next_obs=jnp.zeros(1),
                                                  done=0.0)))
    for i in range(n):
        buf = add(buf, jnp.float32(i))
    return buf


@pytest.mark.parametrize("capacity,n", [(100, 60), (100, 250)])   # partly filled, wrapped
def test_recent_sampling(capacity, n):
    buf = _filled_buffer(capacity, n)
    oldest = max(0, n - capacity)
    key = jax.random.PRNGKey(0)
    only_recent = np.asarray(buffer_sample_recent(buf, key, 512, 20, 1.0).reward)
    assert only_recent.min() >= n - 20 and only_recent.max() == n - 1
    assert len(np.unique(only_recent)) == 20                          # the whole window
    half = np.asarray(buffer_sample_recent(buf, key, 512, 20, 0.5).reward)
    assert np.sum(half >= n - 20) >= 256                              # at least the recent half
    assert half.min() >= oldest and half.min() < n - 20               # the rest: whole buffer
    big_window = np.asarray(buffer_sample_recent(buf, key, 512, 10_000, 1.0).reward)
    assert big_window.min() >= oldest                                 # window capped at size


@pytest.mark.parametrize("bad,match", [
    (dict(first_check_delay=150), "multiple of"),
    (dict(wm_recent_sampling=True, wm_recent_fraction=0.0), "wm_recent_fraction"),
    (dict(rollouts="real"), "needs rejection.rollouts='wm'"),
    (dict(world_model="some/dir"), "only used with wm_init='load'"),
    (dict(wm_init="load"), "wm_init='scratch'"),
])
def test_phase2_config_validation(tmp_path, bad, match):
    kw = dict(bad)
    if kw.get("rollouts") == "real":
        kw["wm_finetune_steps"] = 0
    with pytest.raises(ValueError, match=match):
        _cfg(tmp_path, **kw).validate()


def test_method_tags():
    rc = RejectionConfig(enabled=True, interval=500, rollouts="wm", wm_init="scratch",
                         wm_finetune_steps=1000, first_check_delay=20_000)
    assert rc.method_tag() == "alg1-wmscratchft1000-real_buffer-K500-delay20000"
    rc = RejectionConfig(enabled=True, interval=500, rollouts="wm", wm_init="scratch",
                         wm_finetune_steps=1000, wm_recent_sampling=True)
    assert rc.method_tag() == "alg1-wmscratchft1000rec-real_buffer-K500"
    # Phase 1 names are unchanged.
    assert RejectionConfig(enabled=True, interval=500, rollouts="wm",
                           wm_finetune_steps=1000).method_tag() == "alg1-wmft1000-real_buffer-K500"
    assert RejectionConfig().method_tag() is None
