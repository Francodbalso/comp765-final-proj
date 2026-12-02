# comp765-final-proj

World-model rollouts for post-update-return-aware policy stabilization, extending
Rahn et al., *Policy Optimization in a Noisy Neighborhood* (NeurIPS 2023,
[code](https://github.com/nathanrahn/return-landscapes)).

Setting: train TD3/SAC in a nominal Brax "sim", fit a world model on the sim replay
buffer, then fine-tune on a "real" system (same env, perturbed physical parameters)
using the paper's post-update-CVaR rejection (Algorithm 1) with rollouts in the world
model. **Current state: training infrastructure only** (no Algorithm 1 / world model yet).

## Setup

### Local (macOS, CPU; for development and tests)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q          # ~2.5 min on CPU
```

### Compute Canada (GPU)
```bash
bash cluster/setup_cc.sh                                   # login node, once
sbatch --account=def-YOURPI cluster/check_gpu.sbatch       # GPU check + backend benchmark
sbatch --account=def-YOURPI cluster/train.sbatch --algo td3 --env.name hopper --num-seeds 10
```
Compute nodes have no internet, so jobs log to wandb **offline**. Upload afterwards from a
login node with `wandb sync $SCRATCH/wmstab/runs/<run>/wandb/offline-run-*`.
Run `wandb login` once on the login node first.

## Training

```bash
python scripts/train.py --algo td3 --env.name hopper --num-seeds 5
python scripts/train.py --algo sac --env.name walker2d --env.backend mjx
python scripts/train.py --env.physics.mass-scale 1.3 --env.physics.actuator-scale 0.8   # train on a perturbed system
python scripts/train.py --help                                                          # all options
```
All seeds of a job are vmapped in one process (as in the paper). Each run writes to
`<out_dir>/<run_name>/`:
- `config.json`: full config (reload with `wmstab.checkpoint.load_config`)
- `checkpoints/agent_<step>.msgpack`: all networks + optimizer states, leading axis = seed
- `buffer_<final_step>.npz`: replay buffer incl. simulator `(q, qd)` per transition

`wmstab.checkpoint.load_run(run_dir, step)` returns `(cfg, agent, states, buffer)`.

Logged metrics: `train/*` (losses, completed-episode returns, steps/s) every
`log_interval` steps; `eval/return` (mean over `eval_episodes` noisy resets) and
`eval/ref_return` (deterministic return from the reference start state s_I, the paper's
R(θ)) every `eval_interval` steps. Each metric is logged per seed plus mean/min/max.

## Code layout

| Module | Contents |
|---|---|
| `wmstab/config.py` | Dataclass configs (CLI via tyro). `PhysicsConfig` defines sim vs. real. |
| `wmstab/envs.py` | Brax env builders, physics perturbations, `reset_to(q, qd)` for restarting from buffer states. |
| `wmstab/agents/` | TD3 and SAC as pure functions over a state pytree (`init`, `explore_action`, `policy`, `update`, `actor_step`). |
| `wmstab/buffer.py` | On-device functional replay buffer + save/load. |
| `wmstab/evaluation.py` | Rollouts against any env-like `reset`/`step` object (sim, real, or a future world model). |
| `wmstab/landscape.py` | Post-update return sampling and statistics (LTP, CVaR, mode), ported from the paper. |
| `wmstab/trainer.py` | Jitted collect + update loop; `trainer.carry` holds every seed's agent, buffer, env state. |
| `scripts/train.py`, `scripts/benchmark.py` | CLI entry points. |

Extension points for the upcoming stages:
- **Algorithm 1** needs `agent.update` (to propose an update), `landscape.post_update_returns`
  (to score current vs. proposed params) and `evaluation.returns_for_params`.
- **World model**: anything with `reset(key)` / `step(state, action)` returning objects with
  `.obs`, `.reward`, `.done` plugs into `evaluation` and `landscape` unchanged.
- **Sim → real**: build the real system with `EnvConfig(physics=PhysicsConfig(...))`;
  `load_run` gives the sim-trained agent and buffer to start from.

## Differences from the paper's setup
- **Brax 0.12.4 / JAX 0.10.2 instead of Brax 0.0.13.** Versions are the newest the Alliance wheelhouse has (cluster pip cannot use PyPI binaries). The paper's pinned stack (JAX 0.3, a Python 3.9 /
  CUDA 11 jaxlib wheel) cannot be installed on Apple Silicon or with current CUDA. Modern
  Brax uses different physics, so absolute returns are not comparable to the paper's.
- **Backend.** Default `generalized` (Brax's default for these envs). `mjx` is also
  supported. `positional`/`spring` ignore mass changes, so they are refused for perturbed
  physics.
- **Env API.** Recent Brax prints a "not actively maintained" warning (it points to MJX /
  MuJoCo Playground). The pinned versions are stable, and Brax keeps the gym-style
  locomotion tasks with terminations that make failures easy to identify.
- TD3/SAC hyperparameters follow the paper's Table 1 / jaxrl code. Adam ε defaults to
  1e-8 as in their code (Table 1 lists 1.5e-4; set with `--td3.adam-eps`).
