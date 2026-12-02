# comp765-final-proj

World-model rollouts for post-update-return-aware policy stabilization, extending
Rahn et al., *Policy Optimization in a Noisy Neighborhood* (NeurIPS 2023,
[code](https://github.com/nathanrahn/return-landscapes)).

## Project plan

1. Train TD3/SAC in a nominal Brax **"sim"** and fit a **world model** on the sim replay buffer.
2. Fine-tune on a **"real"** system: the same Brax env with perturbed physical parameters
   (mass, friction, actuator strength, gravity). Use the paper's post-update-CVaR
   rejection (Algorithm 1), with the post-update rollouts done **in the world model**
   rather than on the expensive real system.
3. Planned comparisons:
   - (a) using vs. not using Algorithm 1 (true-sim rollouts, no world model) during sim
     training, to "prepare" the policy for stability;
   - (b) fine-tuning the world model on real data vs. not.
4. Focus environments: `hopper` and `walker2d`. Their failures are terminations, so they
   are easy to identify.

**Status:** training infrastructure is done and verified on CPU (Mac) and GPU (Fir).
Algorithm 1 and the world model are not implemented yet.

**Planned next step:** check that noisy neighborhoods exist in this Brax version at all,
before building on them. Train TD3 on hopper and walker2d, then measure post-update
return distributions (mean, std, LTP, CVaR) at several checkpoints with
`wmstab.landscape.post_update_returns`.

## Setup

### Local (macOS, CPU; for development and tests)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q          # 20 tests, ~3 min on CPU
```

### Fir (Alliance / Compute Canada, GPU)
Run everything from the **repo root**: job scripts use relative paths (`.venv`, `outs/`, `results/`).
```bash
bash cluster/setup_cc.sh               # login node, once (builds MuJoCo, ~10 min)
wandb login                            # once
sbatch cluster/check_gpu.sbatch        # GPU check + backend/seed benchmark
sbatch cluster/train.sbatch --algo td3 --env.name hopper --num-seeds 20 --seed 0
```
- SLURM logs: `outs/<job-name>-<job-id>.out/.err`. The `outs/` folder must exist before
  `sbatch`, otherwise SLURM silently drops the logs. It is tracked via `outs/.gitkeep`.
- Run outputs: `results/<run_name>/` (gitignored).
- wandb runs **online**: Fir compute nodes have internet access.
- The account (`def-dprecup`) is set in the job scripts.

### Cluster environment notes (lessons learned)
- **Pip on Fir only sees the Alliance wheelhouse.** It refuses PyPI's prebuilt
  (manylinux) binary wheels. That is why the core stack is pinned to wheelhouse versions in
  `pyproject.toml`. Check `avail_wheels "jax*" brax flax optax` before bumping anything.
- **jax, jaxlib and the CUDA plugin must share one version.** The wheelhouse's newest CUDA
  plugin is `jax-cuda12-plugin==0.10.2`, which fixes JAX at 0.10.2. The `cuda` extra
  installs that plugin rather than `jax[cuda12]`, whose bundled `nvidia-*` packages are not
  in the wheelhouse. No `module load cuda` was needed.
- **MuJoCo is not in the wheelhouse**, so `cluster/install_mujoco_cc.sh` (called by
  `setup_cc.sh`) builds the Python bindings from source:
  - It downloads the matching MuJoCo binary release into `.deps/` and sets `MUJOCO_PATH` /
    `MUJOCO_PLUGIN_PATH`.
  - It builds GLFW with `-DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=OFF`, because Fir lacks
    Wayland/X11 dev packages. GLFW is only used by MuJoCo's interactive viewer.
  - The library is copied into the installed package, so jobs need no extra environment
    variables.
- **Fir requires a GPU model in every GPU job.** The scripts request an H100 MIG slice
  (`nvidia_h100_80gb_hbm3_3g.40gb:1`). Override on the command line, e.g.
  `sbatch --gpus-per-node=h100:1 ...` for a full card.
- `Failed to import warp` / `mujoco_warp` messages at import time are harmless: MJX probes
  for an optional backend we don't use.

### Throughput (Fir, H100 3g.40gb MIG slice, TD3, from `scripts/benchmark.py`)

| env | backend | steps/s per seed (1 → 20 seeds) | total steps/s at 20 seeds |
|---|---|---|---|
| hopper | generalized | 94 → 92 | 1,837 |
| hopper | mjx | 42 → 34 | 686 |
| walker2d | generalized | 77 → 76 | 1,528 |
| walker2d | mjx | 33 → 26 | 529 |

- **Use `generalized`** (the default). It is 2.5–3× faster than `mjx` here.
- **Run ≥20 seeds per job.** Per-seed speed is flat up to 20 seeds, so extra seeds are
  nearly free. Each step is a chain of many tiny kernels (physics substeps, then small-MLP
  updates), so a single run is latency-bound and a full H100 would not make it faster.
  One seed is actually faster on a laptop CPU (~320 steps/s).
- **1M steps takes ~3 h (hopper) or ~3.7 h (walker2d)**, plus a few minutes of evaluation.
- **Memory:** replay buffers live on the GPU, at roughly 160 MB (hopper) or 245 MB
  (walker2d) per seed per 1M transitions. At the end of training the buffer is copied to
  host RAM once to be saved, about 5 GB for 20 walker2d seeds. Keep job `--mem` at about
  1.5× that plus a couple of GB.

## Training

```bash
python scripts/train.py --algo td3 --env.name hopper --num-seeds 5
python scripts/train.py --algo sac --env.name walker2d
python scripts/train.py --env.physics.mass-scale 1.3 --env.physics.actuator-scale 0.8   # train on a perturbed system
python scripts/train.py --help                                                          # all options
```
**Seeds:** `--num-seeds N` trains N fully independent runs (seeds `seed … seed+N-1`), each
with its own networks, env and replay buffer, vmapped in one process as in the paper. Use
non-overlapping `--seed` ranges across jobs.

Each run writes to `<out_dir>/<run_name>/`:
- `config.json`: full config (reload with `wmstab.checkpoint.load_config`)
- `checkpoints/agent_<step>.msgpack`: all networks + optimizer states, leading axis = seed
  (saved at `checkpoint_steps` and at the final step)
- `buffer_<final_step>.npz`: replay buffer, including simulator `(q, qd)` per transition,
  leading axis = seed

`wmstab.checkpoint.load_run(run_dir, step)` returns `(cfg, agent, states, buffer)`. Index one
seed with `jax.tree.map(lambda x: x[i], states)`.

**Logged metrics** (one wandb run per job; each metric per seed plus mean/min/max):
- every `log_interval` steps: `train/*` (losses, completed-episode returns, steps/s);
- every `eval_interval` steps:
  - `eval/return`: mean over `eval_episodes` resets with the training reset noise;
  - `eval/ref_return`: deterministic return from the fixed reference start state s_I,
    i.e. the paper's R(θ).

## Post-update return distributions

```bash
sbatch cluster/post_update.sbatch results/<run_name>        # one run
sbatch cluster/post_update.sbatch results --num-samples 500 # every run in the folder
```
`scripts/post_update_returns.py` processes every checkpoint (or `--steps ...`). For each
seed it samples `--num-samples` single actor updates on minibatches from the replay buffer
*as it was at that checkpoint*, then rolls each updated policy out from s_I.
- **wandb:** one run per training run, named `<run_name>-post_update`, x-axis = checkpoint step:
  - `post_update/{mean,std,skewness,mode,ltp,cvar0.1,pre_return,mean_minus_pre}`, per seed
    plus seed mean/min/max;
  - `post_update_hist/seed<i>` and `post_update_hist/all_seeds` histograms;
  - `post_update/table` with one row per (step, seed).
- **Cache:** raw returns go to `<run_dir>/post_update/<settings>/step_<step>.npz` (`pre`: [seeds],
  `post`: [seeds, samples]). Reruns skip cached checkpoints unless `--overwrite`.
- **GPU memory:** `--seed-batch` seeds are processed in parallel (default 4). Lower it if
  the GPU runs out of memory.

## Code layout

| Module | Contents |
|---|---|
| `wmstab/config.py` | Dataclass configs (CLI via tyro). `PhysicsConfig` defines sim vs. real. |
| `wmstab/envs.py` | Brax env builders, physics perturbations, `reset_to(q, qd)` for restarting from buffer states. |
| `wmstab/agents/` | TD3 and SAC as pure functions over a state pytree (`init`, `explore_action`, `policy`, `update`, `actor_step`). |
| `wmstab/buffer.py` | On-device functional replay buffer + save/load. |
| `wmstab/evaluation.py` | Rollouts against any env-like `reset`/`step` object (sim, real, or a future world model). |
| `wmstab/landscape.py` | Post-update return sampling and statistics (LTP, CVaR, mode), ported from the paper. |
| `wmstab/trainer.py` | Jitted collect + update loop; `trainer.carry` holds every seed's agent, buffer, env state; `trainer.hooks` run after each chunk. |
| `scripts/train.py`, `scripts/benchmark.py`, `scripts/post_update_returns.py` | CLI entry points. |
| `cluster/` | Fir setup (`setup_cc.sh`, `install_mujoco_cc.sh`) and SLURM jobs (`check_gpu.sbatch`, `train.sbatch`, `post_update.sbatch`). |

Extension points for the upcoming stages:
- **Algorithm 1** needs `agent.update` (to propose an update), `landscape.post_update_returns`
  (to score current vs. proposed params) and `evaluation.returns_for_params`.
- **World model:** anything with `reset(key)` / `step(state, action)` returning objects with
  `.obs`, `.reward`, `.done` plugs into `evaluation` and `landscape` unchanged.
- **Sim → real:** build the real system with `EnvConfig(physics=PhysicsConfig(...))`.
  `load_run` gives the sim-trained agent and buffer to start from.
- **WM fidelity checks:** `envs.reset_to(env, template, q, qd)` restarts the true simulator
  from any buffer state. This is exact up to float32 round-off, and long rollouts can
  amplify that difference.

## Implementation notes and differences from the paper
- **Software stack.** Brax 0.12.4 / JAX 0.10.2 / Python 3.12, instead of the paper's
  Brax 0.0.13 / JAX 0.3 / Python 3.9 + CUDA 11. Their stack can't be installed on Apple
  Silicon or with current CUDA. Modern Brax uses different physics, so absolute returns are
  not comparable to the paper's.
- **Physics perturbations.** These work on the `generalized` and `mjx` backends, and both
  parameter sets that Brax keeps are scaled (MuJoCo fields and Brax `link`/`actuator`
  fields). `positional`/`spring` ignore mass changes, so perturbations are refused there.
- **Brax deprecation warning.** Brax prints a "not actively maintained" warning that points
  to MJX / MuJoCo Playground. The pinned versions are stable, and Brax keeps the gym-style
  locomotion tasks with terminations.
- **Hyperparameters.** TD3/SAC follow the paper's Table 1 and jaxrl code: 256×256 MLPs,
  orthogonal init, lr 3e-4, batch 256, τ=0.005, TD3 policy delay 2, exploration noise 0.1,
  SAC target entropy −|A|/2. Adam ε defaults to 1e-8 as in their code (Table 1 lists
  1.5e-4; set it with `--td3.adam-eps`).
- **Post-update perturbation.** `agent.actor_step` applies one actor-only gradient step
  (with the actor's Adam state) on a fresh minibatch, matching the paper's code. Post-update
  returns are rolled out from the zero-noise reference state (`envs.make_reference_env`).
