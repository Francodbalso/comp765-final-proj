"""Tests of the fine-tuning stage: init from checkpoint, warmup, world model, Algorithm 1."""

import dataclasses
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from wmstab.checkpoint import load_run
from wmstab.config import (EnvConfig, PhysicsConfig, RejectionConfig, TrainConfig, WandbConfig,
                           WorldModelConfig)
from wmstab.envs import make_base_env
from wmstab.evaluation import rollout_return
from wmstab.trainer import Trainer
from wmstab.world_model import (TERMINATION, WorldModel, WorldModelEnv, fit_normalizer,
                                load_world_model, save_world_model, train_steps)

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    """A tiny 2-seed "sim" run with a checkpoint and a saved buffer."""
    out = tmp_path_factory.mktemp("runs")
    cfg = TrainConfig(
        env=EnvConfig(name="hopper"), num_seeds=2, total_steps=600, start_training=200,
        log_interval=100, eval_interval=600, eval_episodes=1, buffer_capacity=1000, batch_size=32,
        checkpoint_steps=(), out_dir=str(out), run_name="src", wandb=WandbConfig(mode="disabled"),
    )
    Trainer(cfg).run()
    return out / "src"


def _finetune_cfg(source_run, tmp_path, **rejection):
    ft = _script("finetune")
    args = ft.FinetuneArgs(
        init_from=str(source_run), physics=PhysicsConfig(mass_scale=1.2), total_steps=600,
        start_training=200, log_interval=100, eval_interval=600, eval_episodes=1,
        checkpoint_steps=(), out_dir=str(tmp_path), run_name="ft",
        rejection=RejectionConfig(**rejection), wandb=WandbConfig(mode="disabled"))
    return ft.finetune_config(args)


@pytest.mark.parametrize("name", ["hopper", "walker2d", "halfcheetah"])
def test_termination_rule_matches_env(name):
    env = make_base_env(EnvConfig(name=name))
    step, reset = jax.jit(env.step), jax.jit(env.reset)
    s = reset(jax.random.PRNGKey(0))
    key, n_done = jax.random.PRNGKey(1), 0
    for i in range(400):
        key, k = jax.random.split(key)
        ns = step(s, jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0))
        assert float(TERMINATION[name](ns.obs)) == float(ns.done), f"step {i}"
        n_done += int(ns.done)
        s = reset(k) if ns.done else ns
    if name == "halfcheetah":
        assert n_done == 0   # never terminates
    else:
        assert n_done > 0    # the rule was exercised on real terminations


def test_finetune_inherits_source_and_loads_checkpoint(source_run, tmp_path):
    cfg = _finetune_cfg(source_run, tmp_path)
    assert cfg.env.physics.mass_scale == 1.2 and cfg.num_seeds == 2 and cfg.batch_size == 32
    assert cfg.warmup_actions == "policy" and cfg.buffer_capacity == 600
    tr = Trainer(cfg)
    _, agent, src_states, _ = load_run(source_run, load_buffer=False)
    for a, b in zip(jax.tree.leaves(src_states), jax.tree.leaves(tr.carry.agent)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Warmup collects with the exploration policy: actions = clip(policy(obs) + 0.1 * noise).
    tr.train_steps(cfg.start_training)
    buf = jax.device_get(tr.carry.buffer)
    for i in range(cfg.num_seeds):
        p = jax.tree.map(lambda x: x[i], agent.actor_params(src_states))
        greedy = np.asarray(agent.policy(p, buf.obs[i, :200]))
        assert np.abs(buf.action[i, :200] - greedy).max() < 0.6   # random actions would not be
        assert np.abs(buf.action[i, :200] - greedy).mean() < 0.12


def test_world_model_train_save_load_rollout(source_run, tmp_path):
    _, agent, states, buf = load_run(source_run)
    env = make_base_env(EnvConfig(name="hopper"))
    model = WorldModel(WorldModelConfig(ensemble_size=3, hidden_dims=(64, 64), batch_size=64),
                       env.observation_size, env.action_size, "hopper")
    norms = jax.vmap(fit_normalizer)(buf)
    wm = jax.vmap(model.init)(jax.random.split(jax.random.PRNGKey(0), 2), norms)
    tx = optax.adam(1e-3)
    opt = jax.vmap(tx.init)(wm.params)
    fit = jax.jit(jax.vmap(lambda s, o, b, k: train_steps(model, tx, s, o, b, k, 200)))
    keys = jax.random.split(jax.random.PRNGKey(1), 2)
    wm, opt, first = fit(wm, opt, buf, keys)
    wm, opt, later = fit(wm, opt, buf, keys)
    assert np.all(np.asarray(later) < np.asarray(first))

    path = save_world_model(model, wm, tmp_path / "wm", source_buffer="x")
    model2, wm2, info = load_world_model(path)
    assert info["num_seeds"] == 2 and model2.cfg == model.cfg
    for a, b in zip(jax.tree.leaves(wm), jax.tree.leaves(wm2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    s0 = jax.tree.map(lambda x: x[0], wm2)
    wm_env = WorldModelEnv(model2, s0)
    init = wm_env.init(env.reset(jax.random.PRNGKey(0)).obs)
    p = jax.tree.map(lambda x: x[0], agent.actor_params(states))
    ret, length = jax.jit(lambda: rollout_return(wm_env, agent.policy, p, init, 200))()
    assert np.isfinite(float(ret)) and 0 < float(length) <= 200


@pytest.mark.parametrize("perturbation", ["real_buffer", "gaussian"])
def test_rejection_pairs_samples_and_reverts(source_run, tmp_path, perturbation):
    cfg = _finetune_cfg(source_run, tmp_path, enabled=True, interval=100, num_samples=8,
                        horizon=50, perturbation=perturbation)
    tr = Trainer(cfg)
    rej = tr.rejection
    tr.train_steps(cfg.start_training + 100)       # warmup + 100 updates, then one check
    assert rej.checks == 1
    for a, b in zip(jax.tree.leaves(tr.carry.agent), jax.tree.leaves(rej.anchor)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))   # carry == new anchor

    # Paired neighbors: an agent compared with itself has exactly equal statistics.
    buf = tr.carry.buffer if perturbation == "real_buffer" else None
    out = rej._check(rej.anchor, rej.anchor, buf, None, jax.random.PRNGKey(3))
    np.testing.assert_array_equal(np.asarray(out["cvar_anchor"]), np.asarray(out["cvar_current"]))

    # Per-seed merge: seed 0 accepts, seed 1 reverts (everything, or only the actor).
    tr.train_steps(100)  # the check at this step already merged; build fresh states to merge
    anchor = rej.anchor
    current = jax.tree.map(lambda x: x + 1.0 if jnp.issubdtype(x.dtype, jnp.floating) else x,
                           anchor)
    accept = np.array([True, False])
    merged = rej._merge(accept, current, anchor)
    pick = lambda t, i: jax.tree.leaves(jax.tree.map(lambda x: x[i], t))
    for m, c in zip(pick(merged, 0), pick(current, 0)):
        np.testing.assert_array_equal(np.asarray(m), np.asarray(c))
    for m, a in zip(pick(merged, 1), pick(anchor, 1)):
        np.testing.assert_array_equal(np.asarray(m), np.asarray(a))

    rej.rc = dataclasses.replace(rej.rc, revert_critic=False)
    merged = rej._merge(accept, current, anchor)
    for m, a in zip(pick(merged.actor, 1), pick(anchor.actor, 1)):
        np.testing.assert_array_equal(np.asarray(m), np.asarray(a))
    for m, c in zip(pick(merged.critic, 1), pick(current.critic, 1)):
        np.testing.assert_array_equal(np.asarray(m), np.asarray(c))


def test_finetune_with_world_model_and_sim_buffer(source_run, tmp_path):
    """Baseline 2's machinery end to end: sim-buffer neighbors, world model fine-tuned online."""
    wm_script = _script("train_world_model")
    wm_script.main(wm_script.Args(
        run_dir=str(source_run), wm=WorldModelConfig(ensemble_size=2, hidden_dims=(32, 32),
                                                     train_steps=200, holdout=50),
        log_every=100, wandb=WandbConfig(mode="disabled")))
    cfg = _finetune_cfg(source_run, tmp_path, enabled=True, interval=100, num_samples=4,
                        horizon=30, rollouts="wm", perturbation="sim_buffer",
                        wm_finetune_steps=20)
    tr = Trainer(cfg)
    before = jax.tree.leaves(jax.device_get(tr.rejection.wm.params))
    tr.run()
    assert tr.rejection.checks == 4
    after = jax.tree.leaves(jax.device_get(tr.rejection.wm.params))
    assert any(not np.array_equal(a, b) for a, b in zip(before, after))  # fine-tuned online
    assert load_run(Path(cfg.out_dir) / cfg.run_name)[0] == cfg       # config round-trips


def test_check_interval_independent_of_log_interval(source_run, tmp_path):
    """K need not divide log_interval: checks every K updates, train/* still logged every
    log_interval steps, and the smaller jitted chunks do not change training itself."""
    runs = {}
    for name, rej in [("plain", {}),
                      ("k30", dict(enabled=True, interval=30, num_samples=2, horizon=10))]:
        tr = Trainer(_finetune_cfg(source_run, tmp_path / name, **rej))
        logged, checks = [], []
        tr.hooks.append(lambda t, m: logged.append((t.step, m)))
        if tr.rejection is not None:   # record when checks happen, without changing the agent
            tr.rejection.check = lambda t, step: checks.append(step)
        tr.run()
        runs[name] = (tr, logged, checks)

    (plain, plain_log, _), (k30, k30_log, checks) = runs["plain"], runs["k30"]
    assert plain.chunk == 100 and k30.chunk == 10
    assert checks == list(range(230, 601, 30))                 # every 30 updates after warmup
    assert [s for s, _ in k30_log] == [s for s, _ in plain_log] == list(range(100, 601, 100))
    for (_, a), (_, b) in zip(plain_log, k30_log):
        assert a.keys() == b.keys()
        for k in a.keys() - {"sps"}:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-4, atol=1e-6, equal_nan=True, err_msg=k)
    for a, b in zip(jax.tree.leaves(plain.carry.agent), jax.tree.leaves(k30.carry.agent)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-6)
