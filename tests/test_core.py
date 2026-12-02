"""Fast CPU tests of the pieces later stages will build on."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from wmstab.agents import make_agent
from wmstab.buffer import buffer_add, buffer_init, buffer_load, buffer_save
from wmstab.config import EnvConfig, PhysicsConfig, SACConfig, TD3Config, TrainConfig, WandbConfig
from wmstab.envs import make_base_env, make_reference_env, reset_to, scale_system
from wmstab.evaluation import rollout_return
from wmstab.landscape import cvar, left_tail_probability, post_update_returns


def _final_q(env, steps=40):
    s = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    a = 0.5 * jnp.ones(env.action_size)
    for _ in range(steps):
        s = step(s, a)
    return np.asarray(s.pipeline_state.q)


@pytest.mark.parametrize("backend", ["generalized", "mjx"])
@pytest.mark.parametrize("field", ["mass_scale", "friction_scale", "actuator_scale", "gravity_scale"])
def test_physics_perturbation_changes_dynamics(backend, field):
    nominal = _final_q(make_base_env(EnvConfig(name="hopper", backend=backend)))
    again = _final_q(make_base_env(EnvConfig(name="hopper", backend=backend)))
    np.testing.assert_allclose(nominal, again)  # deterministic
    scale = 0.3 if field == "friction_scale" else 1.5
    phys = PhysicsConfig(**{field: scale})
    perturbed = _final_q(make_base_env(EnvConfig(name="hopper", backend=backend, physics=phys)))
    assert np.abs(perturbed - nominal).max() > 1e-3, f"{field} had no effect on {backend}"


def test_traced_scale_system_matches_apply_physics():
    """scripts/physics_sweep.py swaps a traced `scale_system` into env.sys inside jit."""
    phys = PhysicsConfig(mass_scale=1.3, friction_scale=0.6, actuator_scale=0.8, gravity_scale=1.1)
    expected = _final_q(make_base_env(EnvConfig(name="hopper", physics=phys)))
    env = make_base_env(EnvConfig(name="hopper"))
    base = env.sys

    def final_q(scales):
        env.sys = scale_system(base, *scales)
        try:
            s = env.reset(jax.random.PRNGKey(0))
            a = 0.5 * jnp.ones(env.action_size)
            s = jax.lax.fori_loop(0, 40, lambda _, s: env.step(s, a), s)
            return s.pipeline_state.q
        finally:
            env.sys = base

    got = jax.jit(final_q)(jnp.array([1.3, 0.6, 0.8, 1.1]))
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)


def test_perturbation_rejected_on_unsupported_backend():
    with pytest.raises(ValueError):
        make_base_env(EnvConfig(name="hopper", backend="positional",
                                physics=PhysicsConfig(mass_scale=1.2)))


@pytest.mark.parametrize("name", ["hopper", "walker2d", "halfcheetah", "ant"])
def test_reset_to_reproduces_state(name):
    env = make_base_env(EnvConfig(name=name))
    step = jax.jit(env.step)
    s = env.reset(jax.random.PRNGKey(1))
    for i in range(10):
        s = step(s, 0.3 * jnp.sin(jnp.arange(env.action_size) + i))
    r = reset_to(env, env.reset(jax.random.PRNGKey(2)), s.pipeline_state.q, s.pipeline_state.qd)
    np.testing.assert_allclose(r.obs, s.obs, atol=1e-5)
    a = 0.2 * jnp.ones(env.action_size)
    # Rebuilding derived pipeline quantities from (q, qd) differs at float32 round-off level.
    np.testing.assert_allclose(step(r, a).obs, step(s, a).obs, rtol=1e-3, atol=1e-4)


def test_reference_env_is_deterministic():
    env = make_reference_env(EnvConfig(name="hopper"))
    s0 = env.reset(jax.random.PRNGKey(0))
    s1 = env.reset(jax.random.PRNGKey(123))
    np.testing.assert_array_equal(s0.obs, s1.obs)


def test_buffer_roundtrip_with_wraparound(tmp_path):
    buf = buffer_init(5, obs_dim=2, act_dim=1, nq=1, nqd=1)
    for i in range(7):  # wraps around: holds transitions 2..6
        buf = buffer_add(buf, dict(obs=jnp.full(2, i), action=jnp.full(1, i), reward=i, mask=1.0,
                                   next_obs=jnp.full(2, i + 1), done=0.0,
                                   q=jnp.full(1, i), qd=jnp.full(1, i)))
    buffer_save(buf, tmp_path / "b.npz")
    loaded = buffer_load(tmp_path / "b.npz", capacity=8)
    np.testing.assert_array_equal(np.asarray(loaded.reward[:5]), [2, 3, 4, 5, 6])  # oldest first
    assert int(loaded.size) == 5 and int(loaded.ptr) == 5


def test_td3_delayed_actor_update():
    agent = make_agent("td3", TD3Config(policy_delay=2), action_dim=2)
    state = agent.init(jax.random.PRNGKey(0), obs_dim=3)
    from wmstab.agents import Batch
    batch = Batch(obs=jnp.ones((8, 3)), action=jnp.zeros((8, 2)), reward=jnp.ones(8),
                  mask=jnp.ones(8), next_obs=jnp.ones((8, 3)))
    odd, _ = agent.update(state, batch, jax.random.PRNGKey(1), jnp.int32(1))
    even, _ = agent.update(state, batch, jax.random.PRNGKey(1), jnp.int32(2))
    same = jax.tree.leaves(jax.tree.map(lambda a, b: jnp.allclose(a, b), odd.actor, state.actor))
    diff = jax.tree.leaves(jax.tree.map(lambda a, b: jnp.allclose(a, b), even.actor, state.actor))
    assert all(same) and not all(diff)


@pytest.mark.parametrize("algo", ["td3", "sac"])
def test_post_update_returns(algo):
    env = make_reference_env(EnvConfig(name="hopper"))
    cfg = TD3Config() if algo == "td3" else SACConfig()
    agent = make_agent(algo, cfg, env.action_size)
    state = agent.init(jax.random.PRNGKey(0), env.observation_size)
    buf = buffer_init(64, env.observation_size, env.action_size)
    k = jax.random.PRNGKey(3)
    for i in range(64):
        k, k1, k2 = jax.random.split(k, 3)
        buf = buffer_add(buf, dict(obs=jax.random.normal(k1, (env.observation_size,)),
                                   action=jax.random.uniform(k2, (env.action_size,), minval=-1),
                                   reward=1.0, mask=1.0,
                                   next_obs=jax.random.normal(k2, (env.observation_size,)), done=0.0))
    init = env.reset(jax.random.PRNGKey(0))
    rets = jax.jit(lambda key: post_update_returns(agent, state, buf, env, init, key,
                                                   num_samples=8, batch_size=16, horizon=50,
                                                   chunk_size=4))(jax.random.PRNGKey(4))
    assert rets.shape == (8,) and np.isfinite(np.asarray(rets)).all()
    base, _ = rollout_return(env, agent.policy, agent.actor_params(state), init, 50)
    # Updates are small, so post-update returns are near (not necessarily equal to) the base return.
    assert np.abs(np.asarray(rets) - float(base)).max() < 0.5 * abs(float(base)) + 10


def test_landscape_statistics():
    good = np.full(950, 1000.0)
    bad = np.full(50, 100.0)
    rets = jnp.asarray(np.concatenate([good, bad]))
    assert abs(float(left_tail_probability(rets)) - 0.05) < 1e-6
    assert abs(float(cvar(rets, 0.1)) - (0.5 * 100 + 0.5 * 1000)) < 1e-3


def test_checkpoint_roundtrip(tmp_path):
    from wmstab.checkpoint import load_run
    from wmstab.trainer import Trainer

    cfg = TrainConfig(
        env=EnvConfig(name="hopper"), num_seeds=2, total_steps=200, start_training=100,
        log_interval=100, eval_interval=200, eval_episodes=1, buffer_capacity=500, batch_size=32,
        checkpoint_steps=(), out_dir=str(tmp_path), run_name="t", wandb=WandbConfig(mode="disabled"),
    )
    tr = Trainer(cfg)
    tr.run()
    cfg2, agent, states, buffer = load_run(tmp_path / "t")
    assert cfg2 == cfg
    for a, b in zip(jax.tree.leaves(states), jax.tree.leaves(jax.device_get(tr.carry.agent))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert buffer.obs.shape == (2, 200, 11) and int(buffer.size[0]) == 200
