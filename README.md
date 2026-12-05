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

**Status:**
- Sim training is done: TD3, 20 seeds, 1M steps, on hopper and walker2d.
- The real systems are chosen (see "Choosing the real system").
- Fine-tuning, Algorithm 1 and the world model are implemented and tested on CPU. They have
  not been run on the GPU yet.

**Next step:** run the four fine-tuning baselines (see "Fine-tuning on the real system").

## Setup

### Local (macOS, CPU; for development and tests)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q          # 29 tests, ~5 min on CPU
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

## Choosing the real system

The real system is the same env with heavier bodies:

| env | real system | zero-shot return ratio, median [q25, q75] | worst seed | fall rate (nominal) |
|---|---|---|---|---|
| hopper | `--physics.mass-scale 1.2` | 0.58 [0.49, 0.71] | 0.30 | 0.80 (0.15) |
| walker2d | `--physics.mass-scale 1.3` | 0.52 [0.30, 0.79] | 0.14 | 0.63 (0.06) |

The numbers above are for the 20 final sim checkpoints (TD3, 1M steps), evaluated zero-shot.
The "return ratio" is each seed's mean return over 10 noisy-reset episodes, divided by its
own nominal-physics return. "Fall rate" is the share of episodes that terminate early.

Why these settings:
- **They hurt enough to fine-tune, but don't break the policy.** Both lose about half their
  return. The sim policy is still a useful starting point, and there is room to improve.
- **Mass degrades gradually in both envs.** For hopper the median ratio goes 0.91, 0.77,
  0.58, 0.44 for mass 1.1, 1.15, 1.2, 1.25. For walker2d it goes 0.86, 0.70, 0.52, 0.29 for
  1.2, 1.25, 1.3, 1.4. The results therefore don't depend on the exact value. The other
  factors have cliffs. Hopper actuator strength goes 0.97, 0.62, 0.31 at 0.95, 0.9, 0.85.
  Walker2d friction goes 0.78 at 0.7 but 0.14 at 0.6.
- **Hopper at 1.2 has a narrow spread across seeds.** That makes per-seed comparisons
  between baselines less noisy.
- **The magnitudes differ per env so that both start equally degraded.** Hopper is much more
  brittle than walker2d. A shared 1.25 would give hopper 0.44 and walker2d 0.70.
- **Physically, it is a heavier robot**, for example one carrying a payload.

Other findings:
- Mass and actuator strength act mostly through their ratio. Scaling both by the same
  factor stays near nominal in both envs, so only one of them is worth perturbing.
- Stronger actuators are harmless for walker2d but hurt hopper. Increasing friction hurts
  both envs.
- A candidate second real system, if needed: friction 0.75 for hopper (ratio 0.63) or 0.7
  for walker2d (0.78). Friction acts through contact, so the mechanism differs from mass.

To reproduce, run `python scripts/physics_sweep.py results/<run> --pair mass actuator`. It
needs no GPU and takes about 16 min per env on a Mac. It evaluates a checkpoint zero-shot on
these physics settings:
- nominal;
- mass, friction, actuator strength and gravity, each varied alone from 0.5× to 2×;
- an optional 2-D grid over a pair of factors.

It writes per-seed and summary CSVs to `<run>/physics_sweep/`. The physics scales are traced
inputs (`envs.scale_system`), so one compiled function covers every setting. Every setting
reuses the same reset keys.

## Fine-tuning on the real system

`scripts/finetune.py <sim_run>` fine-tunes every seed of a sim run on the real system. Each
seed starts from that seed's checkpoint (networks and optimizer states). The run inherits
these from the source run:
- env (name, backend, episode length, reset noise);
- algorithm and network sizes;
- batch size and seeds.

The fine-tuning setup:
- **Budget:** 100k real steps per seed (`--total-steps`).
- **Empty buffer:** the replay buffer starts empty and holds only real transitions. Its
  capacity equals the budget, so nothing is ever dropped.
- **Warmup:** the first 5k steps (`--start-training`) are collected with the agent's
  exploration policy (policy + N(0, 0.1) noise, as in training), without updates. The
  first updates then see 5k real transitions instead of a few minibatches. Uniform-random
  warmup actions would waste real steps and ignore the good policy.
- **Then** standard TD3 updates, one per real step, as in training.
- **Logging:** eval every 2k steps (`eval/return`, `eval/ref_return`, on the real system).
  Checkpoints at 25k, 50k, 75k and the final step, so `post_update.sbatch` also works on
  fine-tuned runs.

### The four baselines

Run these commands from the repo root. Results go to `results/<sim_run>_ft-<method>_<time>/`.
wandb groups them as `<env>_finetune`, with the method in the tags.

```bash
SRC=results/hopper_td3_s0; REAL="--physics.mass-scale 1.2"    # walker2d: results/walker2d_td3_s0, 1.3
ALG1="--rejection.enabled"

# 1. Direct fine-tuning
sbatch cluster/finetune.sbatch $SRC $REAL

# 2. Algorithm 1, world model pretrained on the sim buffer and fine-tuned online on real data
sbatch cluster/train_world_model.sbatch $SRC                      # writes $SRC/world_model
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts wm --rejection.wm-finetune-steps 1000
#    comparison (b), frozen sim world model: omit --rejection.wm-finetune-steps

# 3. Algorithm 1, oracle rollouts in the real system
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts real

# 4. Algorithm 1, frozen world model pretrained on a full real-system TD3 run
sbatch cluster/train.sbatch --algo td3 --env.name hopper --num-seeds 20 --seed 0 \
    --env.physics.mass-scale 1.2 --run-name hopper_td3_real_s0
sbatch cluster/train_world_model.sbatch results/hopper_td3_real_s0
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts wm \
    --rejection.world-model results/hopper_td3_real_s0/world_model
```

Two flags choose how neighbors are sampled for baselines 2–4:
- `--rejection.perturbation {real_buffer,sim_buffer,gaussian}` (default `real_buffer`);
- `--rejection.interval K` (default 1000).

`--rejection.rollouts sim` is also available: rollouts in the nominal simulator, with no
world model. It separates world-model error from the sim-to-real gap.

### Algorithm 1 (`wmstab/rejection.py`)

Rahn et al.'s Algorithm 1 ("post-update-CVaR rejection"), with a check interval:
- **Anchor:** the last accepted agent.
- **Check:** every K updates, for each seed, estimate the post-update return distribution
  at the anchor and at the current agent.
- **Accept** the K updates if CVaR_α(current) ≥ (1 − δ)·CVaR_α(anchor). The current agent
  then becomes the anchor.
- **Reject** otherwise: the agent's networks and optimizer states revert to the anchor.

With K = 1 this is exactly the paper's algorithm.

| option | default | paper |
|---|---|---|
| `interval` (K) | 1000 | 1 (see cost below) |
| `num_samples` (N) | 1000 | 1000 |
| `cvar_alpha` (α) | 0.1 | 0.1 |
| `tolerance` (δ) | 0 | δ in Alg. 1; 0 in their code |
| `perturbation` | `real_buffer` | own buffer, one actor-only step on a 256-sample minibatch |
| `perturbation_std` | 3e-4 | 3e-4, added to every actor parameter (Sec. 4.1, App. A.3) |
| `rollouts` / `horizon` | `real` / 1000 steps from s_I | true env, 1000 steps from s_I |
| `revert_critic` | true | reverts all networks |

**Neighbor sampling.** Each neighbor is sampled one of three ways:
- `real_buffer`: one actor-only update on a minibatch from this run's (scarce) real buffer.
- `sim_buffer`: the same update, on a minibatch from the sim run's 1M-transition buffer.
  This gives more diverse updates, but on sim states.
- `gaussian`: θ + N(0, σ²I) applied to the actor. It probes the same neighborhood, but in
  directions that updates might never take.

**Cost.** Each check rolls out 2N + 1 policies per seed (anchor neighbors, current
neighbors, and the unperturbed current agent) for `horizon` steps, plus 2N actor updates.
That is about twice one checkpoint of `post_update.sbatch`. With the defaults, a run does
(100k − 5k)/1000 = 95 checks. K = 1 would cost 2N·horizon = 2M rollout steps per real
step, which is why K exists. Run time is roughly direct fine-tuning time plus
(95,000 / K) × `reject/check_seconds`. Any K ≥ 1 is allowed, and it does not need to divide
`log_interval`: training runs in jitted chunks of gcd(K, `log_interval`) steps, Python runs
the check between chunks, and `train/*` is still aggregated and logged every
`log_interval` steps. The oracle's (baseline 3) rollouts do not count toward the
real-step budget. Lower `--rejection.seed-batch` (default 2) if the GPU runs out of memory.

**Logged metrics**, per check, per seed plus mean/min/max:
- `reject/accept`, `reject/accept_rate`;
- `reject/{cvar,mean,ltp}_{anchor,current}`;
- `reject/model_return`: the current agent's return in the rollout model;
- `reject/real_return`: the same return in the real system, logged when the rollout model is
  not the real system. It shows how wrong the model is where it matters.
- `reject/wm_loss` (when the world model is fine-tuned online) and `reject/check_seconds`.

### World model (`wmstab/world_model.py`)

The paper gives no guidance here, so the design follows MBPO (Janner et al., 2019):
- **Ensemble:** 5 MLPs (4×200, swish), each mapping the normalized (obs, action) to the
  normalized (Δobs, reward).
- **Training:** MSE loss, Adam at 1e-3, batch 256 per member. Pretraining runs 100k steps
  with 5k transitions per seed held out.
- **Rollouts use the ensemble mean**, so they are deterministic like the simulator. The
  post-update distribution then reflects only policy perturbations.
- **Terminations are not learned.** They use Brax's own rule on the predicted observation:
  hopper z > 0.7 and |angle| < 0.2; walker2d 0.8 < z < 2 and |angle| < 1. A test checks the
  rule against Brax's `done` on random rollouts. A prediction that diverges to NaN/inf
  counts as a fall.
- **Seeds:** one ensemble per seed, trained only on that seed's buffer.
- **Online fine-tuning** (`--rejection.wm-finetune-steps`) runs that many Adam steps
  (lr 1e-4) on the real buffer before each check. It keeps the pretraining normalization.

`scripts/train_world_model.py` reports held-out one-step errors (`wm/holdout_*`). It also
reports each seed's final policy's return from s_I in the model vs. in the env
(`wm/policy_return_*`).

## Code layout

| Module | Contents |
|---|---|
| `wmstab/config.py` | Dataclass configs (CLI via tyro). `PhysicsConfig` defines sim vs. real; `RejectionConfig` (Algorithm 1), `WorldModelConfig`. |
| `wmstab/envs.py` | Brax env builders, physics perturbations (`apply_physics`, traceable `scale_system`), `reset_to(q, qd)` for restarting from buffer states. |
| `wmstab/agents/` | TD3 and SAC as pure functions over a state pytree (`init`, `explore_action`, `policy`, `update`, `actor_step`). |
| `wmstab/buffer.py` | On-device functional replay buffer + save/load. |
| `wmstab/evaluation.py` | Rollouts against any env-like `reset`/`step` object (sim, real, or a future world model). |
| `wmstab/landscape.py` | Post-update return sampling and statistics (LTP, CVaR, mode), ported from the paper. |
| `wmstab/trainer.py` | Jitted collect + update loop; `trainer.carry` holds every seed's agent, buffer, env state; `trainer.hooks` run every `log_interval` steps. The jitted chunk length is `cfg.chunk_length` (gcd of `log_interval` and K with Algorithm 1). Optional init from a checkpoint (`init_from`), policy warmup, Algorithm 1 checks. |
| `wmstab/rejection.py` | Algorithm 1 (post-update-CVaR rejection) every K updates, with real / sim / world-model rollouts and buffer / sim-buffer / Gaussian neighbors. |
| `wmstab/world_model.py` | Ensemble dynamics model, known termination rules, training, save/load, and `WorldModelEnv` (env-like, plugs into `evaluation`). |
| `scripts/train.py`, `scripts/finetune.py`, `scripts/train_world_model.py` | Training in sim, fine-tuning on the real system, world-model pretraining. |
| `scripts/post_update_returns.py`, `scripts/physics_sweep.py`, `scripts/benchmark.py` | Analysis: post-update distributions, zero-shot physics sweep, throughput. |
| `cluster/` | Fir setup (`setup_cc.sh`, `install_mujoco_cc.sh`) and SLURM jobs (`check_gpu`, `train`, `post_update`, `train_world_model`, `finetune`). |

Notes for extending:
- **Any dynamics model** with `step(state, action)` returning objects with `.obs`,
  `.reward` and `.done` plugs into `evaluation` and `landscape` unchanged.
  `WorldModelEnv` is one such model.
- **Algorithm 1 during sim training** (comparison (a)): `scripts/train.py --rejection.enabled
  --rejection.rollouts real` already works. In sim, "real" means the training env.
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
- **Algorithm 1 vs. the paper's code:**
  - *Check interval K.* The paper checks every update.
  - *Replay data is never reverted.* On rejection the paper's code also rolls back the
    replay buffer. Here real transitions are the expensive resource, and they come from
    the deployed (exploration) policy either way.
  - *Both distributions are re-estimated at every check*, as in the paper's pseudocode. The
    paper's code computes the reference CVaR only once. Re-estimating is required here,
    because the world model and the buffer change between checks.
  - *Paired samples.* The anchor's and the current agent's neighbors use the same
    minibatches or noise, so their CVaRs differ only because the agents differ. Test:
    comparing an agent with itself gives exactly equal CVaRs.
  - *Partial revert.* `--rejection.no-revert-critic` reverts only the actor, so the
    critic keeps learning from new real data. This is an option; the default matches the
    paper.
