# comp765-final-proj

Post-update-return-aware policy stabilization with world-model rollouts. This builds on
Rahn et al., *Policy Optimization in a Noisy Neighborhood* (NeurIPS 2023,
[code](https://github.com/nathanrahn/return-landscapes)).

**Contents:**
[Overview](#overview) ·
[Phase 2: Algorithm 1 for general RL training](#phase-2-algorithm-1-for-general-rl-training-current) ·
[Phase 1: sim-to-real fine-tuning](#phase-1-sim-to-real-fine-tuning-complete) ·
[Setup](#setup) ·
[Using the code](#using-the-code) ·
[Reproducing phase 1](#reproducing-phase-1) ·
[Code layout](#code-layout) ·
[Implementation notes](#implementation-notes-and-differences-from-the-paper)

## Overview

Rahn et al. show that one gradient update can make a deep RL policy's return collapse, and
that this risk can be measured from the **post-update return distribution**. Their
Algorithm 1 ("post-update-CVaR rejection") uses it as a safety check during training:
- **Every K updates,** sample many one-step neighbors of the current policy and of the
  last accepted policy (the anchor). Roll each neighbor out and compare the lower tails
  (CVaR) of the two return distributions.
- **Keep the updates** if the current policy's CVaR is no worse than the anchor's.
  Otherwise, revert to the anchor.

The rollouts are the expensive part: each check rolls out 2N + 1 policies for a full
episode. This project asks whether those rollouts can be done in a **learned world model**
instead of the true environment, so that the check costs compute but no environment
samples.

| Phase | Question | Status |
|---|---|---|
| 1 | Does Algorithm 1 with world-model rollouts make **sim-to-real fine-tuning** better than fine-tuning directly? | Complete (TD3; hopper, walker2d) |
| 2 | Does Algorithm 1 improve **ordinary RL training** from scratch, with the world model learned only from the agent's own data? | Current |

## Phase 2: Algorithm 1 for general RL training (current)

Phase 1 used a separate sim run to pretrain the world model. Phase 2 drops the sim-to-real
framing. Each agent trains from scratch on one environment, and Algorithm 1 augments that
training directly.

### Experiment design

- **Algorithms:** TD3 and SAC.
- **Variants, for each algorithm:**
  1. **Baseline:** no Algorithm 1.
  2. **Algorithm 1, true-env rollouts:** the oracle. Its rollouts are not counted as
     environment samples.
  3. **Algorithm 1, world-model rollouts.** The world model is not pretrained. It is first
     fit on the run's own buffer at the end of the warmup phase (`start_training`), then
     fine-tuned online on the growing buffer.
- **Tasks:** hopper, walker2d and halfcheetah to start. Each new task needs a
  world-model termination rule (`world_model.TERMINATION`).
- **Budget:** 200k environment steps per seed to start, K = 500.
- **Comparisons:** variant 3 against variant 2 shows the cost of world-model error. Variants
  2 and 3 against variant 1 show whether Algorithm 1 helps at all outside fine-tuning.
- **Measured:** eval return and `ref_return` over training; post-update CVaR and LTP at
  checkpoints; Algorithm 1 accept rate; model vs. true return of the current policy
  (`reject/model_return` vs. `reject/real_return`); wall-clock cost of the checks.

### Schedule of a world-model run (variant 3)

1. **Warmup** (`--start-training`, default 10k steps): uniform-random actions, no updates.
2. **Delay** (`--rejection.first-check-delay`, a multiple of K): ordinary training. Nothing
   is checked, there is no world model yet, and every update is kept. The buffer fills
   with trajectories of a learning policy, not only random actions.
3. **Initial fit**, when the delay ends: a new ensemble per seed is fit on everything that
   seed has collected (`--rejection.wm.train-steps`, default 15k gradient steps at
   `--rejection.wm.lr` 1e-3, uniform minibatches). The anchor becomes the current agent.
   With a delay of 0, this happens when the warmup ends.
4. **Algorithm 1**: every K steps the world model is fine-tuned, then the check runs.

Every fine-tune first **refits the normalizer** on the whole current buffer, then takes
`--rejection.wm-finetune-steps` Adam steps. The refit adjusts the network's first and last
layers so that it does not change any prediction; only the gradient steps that follow do.

**Recent sampling** (`--rejection.wm-recent-sampling`, off by default) biases fine-tuning
toward the current policy's data. Half of each minibatch (`wm-recent-fraction` 0.5) comes
from the 10k newest transitions (`wm-recent-window`), and the rest from the whole buffer.
The initial fit always samples uniformly.

With the oracle (variant 2), the delay only postpones the first check, so both Algorithm 1
variants start checking at the same step.

### Running it

`cluster/phase2.sh` submits the grid, one job of 20 vmapped seeds per (env, algorithm,
variant). It prints the `sbatch` commands; `--submit` submits them.
```bash
bash cluster/phase2.sh                                  # print the 18 commands
bash cluster/phase2.sh --submit                         # submit them
ENVS=hopper ALGOS=td3 VARIANTS="baseline wm" DELAY=0 bash cluster/phase2.sh --submit
RECENT=1 VARIANTS=wm bash cluster/phase2.sh --submit    # WM variant with recent sampling
bash cluster/phase2.sh --submit --rejection.tolerance 0.05   # extra args go to every job
```
Its defaults are 200k steps, K = 500, a 20k-step delay, 1000 fine-tuning steps per check,
and recent sampling off.
It saves checkpoints every 25k steps, evaluates every 5k steps, and logs to the wandb
group `phase2_<env>`. The header of the script lists every setting. A single run, for
example the world-model variant:
```bash
python scripts/train.py --algo sac --env.name walker2d --total-steps 200000 \
    --rejection.enabled --rejection.interval 500 --rejection.rollouts wm \
    --rejection.wm-init scratch --rejection.wm-finetune-steps 1000 --rejection.first-check-delay 20000
```
Run names are `<env>_<algo>[_<alg1 tag>]_s<seed>_<time>_j<slurm job>`, e.g.
`hopper_sac_alg1-wmscratchft1000-real_buffer-K500-delay20000_s0_…` (with recent sampling,
`wmscratchft1000rec`). The world model
learned in the run is saved to `<run_dir>/world_model` at the end.

**Expected cost** (from phase 1 check timings, 20 seeds): one check takes ~14 s with
world-model rollouts, ~46 s with hopper oracle rollouts and ~128 s with walker2d oracle
rollouts. 200k steps at K = 500 is up to 380 checks: about 1.5 h (world model), 5 h (hopper
oracle) and 14 h (walker2d oracle), on top of under an hour of training.

**Naming:** `--rejection.perturbation real_buffer` means "this run's own buffer". The name
comes from phase 1.

## Phase 1: sim-to-real fine-tuning (complete)

**Setup.** TD3 agents are trained for 1M steps in a nominal Brax **"sim"**. They are then
fine-tuned for 100k steps on a **"real"** system: the same env with heavier bodies (hopper
mass × 1.2, walker2d mass × 1.3, which roughly halves zero-shot return; see
[Choosing the real system](#choosing-the-real-system)). Each variant has 20 seeds, and
Algorithm 1 checks every K = 500 updates. Four fine-tuning variants were compared:

| Variant | Folder suffix | Algorithm 1 rollouts in |
|---|---|---|
| Direct fine-tuning | `ft-direct` | (no Algorithm 1) |
| Alg. 1, oracle | `ft-alg1-real-real_buffer-K500` | the real system |
| Alg. 1, sim WM + online fine-tuning | `ft-alg1-wmft1000-real_buffer-K500` | a world model pretrained on the sim buffer, fine-tuned for 1000 steps on real data before each check |
| Alg. 1, frozen real-trained WM | `ft-alg1-wm-real_buffer-K500` | a frozen world model pretrained on a full 1M-step TD3 run on the real system |

### Results

<!-- TODO: summarize the sim-to-real results here (headline finding, key numbers, figures). -->

*To be written.*

Figures and data come from `scripts/make_plots.py` (see [Plots](#plots)):
- eval return during fine-tuning: `1_hopper_eval_return`, `2_walker2d_eval_return`;
- post-update CVaR₀.₁ and left-tail probability at each checkpoint:
  `3_`/`4_*_post_update_cvar`, `5_`/`6_*_post_update_ltp`;
- extras: Algorithm 1 accept rates, post-update ECDFs at 100k, post-update mean, and a
  revert-critic ablation on hopper.

**Data caveat (walker2d, oracle).** The job stopped at step 85.5k of 100k, with no error in
its log (most likely the time limit). Its eval curve ends at 84k, and it saved no
checkpoints, so it has no post-update data. Its last ~20 checks rejected every seed.

**Data caveat (hopper, sim WM + online fine-tuning).** Two jobs, with and without
`--rejection.no-revert-critic`, started in the same second and shared one run directory.
- The eval curve is from the default job (wandb `0gsu08zi`, revert critic on);
  `make_plots.RUN_OVERRIDES` selects it.
- The no-revert-critic job (`k2cp8kkc`) reached each checkpoint later and overwrote the
  default job's files. So `config.json`, the checkpoints and `post_update/` in that folder
  come from that job.

## Setup

### Local (macOS, CPU; for development and tests)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q          # 41 tests, ~6 min on CPU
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
  Algorithm 1 checks add to this; see [Algorithm 1](#algorithm-1-wmstabrejectionpy).
- **Memory:** replay buffers live on the GPU, at roughly 160 MB (hopper) or 245 MB
  (walker2d) per seed per 1M transitions. At the end of training the buffer is copied to
  host RAM once to be saved, about 5 GB for 20 walker2d seeds. Keep job `--mem` at about
  1.5× that plus a couple of GB.

## Using the code

### Training

```bash
python scripts/train.py --algo td3 --env.name hopper --num-seeds 5
python scripts/train.py --algo sac --env.name walker2d
python scripts/train.py --env.physics.mass-scale 1.3 --env.physics.actuator-scale 0.8   # train on a perturbed system
python scripts/train.py --rejection.enabled --rejection.rollouts real                   # with Algorithm 1 (true-env rollouts)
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

### Algorithm 1 (`wmstab/rejection.py`)

Rahn et al.'s Algorithm 1 ("post-update-CVaR rejection"), with a check interval:
- **Anchor:** the last accepted agent.
- **Check:** every K updates, for each seed, estimate the post-update return distribution
  at the anchor and at the current agent.
- **Accept** the K updates if CVaR_α(current) ≥ (1 − δ)·CVaR_α(anchor). The current agent
  then becomes the anchor.
- **Reject** otherwise: the agent's networks and optimizer states revert to the anchor.

With K = 1 this is exactly the paper's algorithm. Enable it with `--rejection.enabled`;
options are `--rejection.<option>`:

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

**Rollouts** (`rollouts`):
- `real`: the env the agent trains in (the oracle).
- `wm`: a world model (see below). Where it comes from is set by `wm_init`:
  - `load` (default): a pretrained model from `--rejection.world-model`, which defaults to
    `<init_from>/world_model` (phase 1).
  - `scratch`: a new model fit on this run's buffer when the warmup ends (phase 2; see
    [the schedule](#schedule-of-a-world-model-run-variant-3)).

  `--rejection.wm-finetune-steps S` fine-tunes it online before each check.
- `sim`: the nominal simulator. In phase 1 this separates world-model error from the
  sim-to-real gap.

**World-model options** (`--rejection.<option>`):

| option | default | meaning |
|---|---|---|
| `wm_init` | `load` | `load` a pretrained model, or fit one from `scratch` in the run |
| `wm.*` | MBPO sizes, `wm.train_steps` 15000 | architecture and initial fit of a `scratch` model |
| `wm_finetune_steps` | 0 (frozen) | Adam steps on the run's buffer before each check |
| `wm_finetune_lr` | 1e-4 (`load`), `wm.lr` = 1e-3 (`scratch`) | fine-tuning learning rate |
| `wm_refit_normalizer` | off (`load`), on (`scratch`) | refit the normalizer on the whole buffer before each fine-tune |
| `wm_recent_sampling` | off | bias fine-tuning minibatches toward recent transitions |
| `wm_recent_window`, `wm_recent_fraction` | 10000, 0.5 | that share of each minibatch comes from that many newest transitions |
| `first_check_delay` | 0 | steps after the warmup before Algorithm 1 starts (a scratch model is fit at its end); a multiple of K |

The `load` defaults reproduce phase 1 exactly.

**Neighbors** (`perturbation`), each sampled one of three ways:
- `real_buffer`: one actor-only update on a minibatch from this run's own buffer.
- `sim_buffer`: the same update, on a minibatch from another run's buffer (in phase 1, the
  sim run's 1M-transition buffer). This gives more diverse updates, but on that run's
  states.
- `gaussian`: θ + N(0, σ²I) applied to the actor. It probes the same neighborhood, but in
  directions that updates might never take.

**Cost.** Each check rolls out 2N + 1 policies per seed (anchor neighbors, current
neighbors, and the unperturbed current agent) for `horizon` steps, plus 2N actor updates.
That is about twice one checkpoint of `post_update.sbatch`. A run does
(`total_steps` − `start_training` − `first_check_delay`) / K checks, so run time is roughly the run time without
Algorithm 1 plus that many × `reject/check_seconds`. K = 1 would cost 2N·horizon = 2M
rollout steps per environment step, which is why K exists.
- Any K ≥ 1 works, and it does not need to divide `log_interval`. Training runs in jitted
  chunks of gcd(K, `log_interval`) steps, and Python runs the check between chunks.
  `train/*` is still aggregated and logged every `log_interval` steps.
- Oracle rollouts do not count as environment steps.
- Lower `--rejection.seed-batch` (default 2) if the GPU runs out of memory.

**Logged metrics**, per check, per seed plus mean/min/max:
- `reject/accept`, `reject/accept_rate`;
- `reject/{cvar,mean,ltp}_{anchor,current}`;
- `reject/model_return`: the current agent's return in the rollout model;
- `reject/real_return`: the same return in the true env, logged when the rollout model is
  not the true env. It shows how wrong the model is where it matters.
- `reject/wm_loss` (when the world model is fine-tuned online) and `reject/check_seconds`.

A `scratch` world model also logs `reject/wm_pretrain_loss` when it is fit, with
`reject/model_return` and `reject/real_return` for the agent at that moment.

### World model (`wmstab/world_model.py`)

The paper gives no guidance here, so the design follows MBPO (Janner et al., 2019):
- **Ensemble:** 5 MLPs (4×200, swish), each mapping the normalized (obs, action) to the
  normalized (Δobs, reward).
- **Training:** MSE loss, Adam at 1e-3, batch 256 per member. Pretraining runs 100k steps
  with 5k transitions per seed held out.
- **Rollouts use the ensemble mean**, so they are deterministic like the simulator. The
  post-update distribution then reflects only policy perturbations.
- **Terminations are not learned.** They use Brax's own rule on the predicted observation:
  hopper z > 0.7 and |angle| < 0.2; walker2d 0.8 < z < 2 and |angle| < 1; halfcheetah
  never terminates. A test checks the rule against Brax's `done` on random rollouts. A
  prediction that diverges to NaN/inf counts as a fall.
- **Seeds:** one ensemble per seed, trained only on that seed's buffer.
- **Online fine-tuning** (`--rejection.wm-finetune-steps`) runs that many Adam steps on the
  run's buffer before each check (lr 1e-4 for a loaded model, 1e-3 for a scratch one). The
  Adam state carries over between fine-tunes. Minibatches are uniform over the buffer, or
  biased toward recent transitions with `--rejection.wm-recent-sampling`.
- **Normalizer refits** (`--rejection.wm-refit-normalizer`; on by default for scratch
  models): before each fine-tune the normalization statistics are recomputed on the whole
  current buffer. `WorldModel.renormalize` folds the change into the first layer (input
  statistics) and the last layer (output statistics), so the refit leaves every prediction
  unchanged. A loaded model keeps its pretraining normalization by default, as in phase 1.

Pretrain a world model on a finished run's buffer:
```bash
sbatch cluster/train_world_model.sbatch results/<run_name>        # writes results/<run_name>/world_model
```
`scripts/train_world_model.py` reports held-out one-step errors (`wm/holdout_*`). It also
reports each seed's final policy's return from s_I in the model vs. in the env
(`wm/policy_return_*`).

### Post-update return distributions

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

## Reproducing phase 1

### Choosing the real system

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
  between variants less noisy.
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

### Fine-tuning setup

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

### Commands for the four variants

Run these from the repo root. Results go to `results/<sim_run>_ft-<method>_<time>/`; the
folders in `results/` were renamed to `<env>_td3_<suffix>` afterwards. wandb groups the runs
as `<env>_finetune`, with the method in the tags.

```bash
SRC=results/hopper_td3_s0; REAL="--physics.mass-scale 1.2"    # walker2d: results/walker2d_td3_s0, 1.3
ALG1="--rejection.enabled --rejection.interval 500"

# Direct fine-tuning
sbatch cluster/finetune.sbatch $SRC $REAL

# Alg. 1, oracle (real-system rollouts)
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts real

# Alg. 1, sim world model + online fine-tuning on real data
sbatch cluster/train_world_model.sbatch $SRC                      # writes $SRC/world_model
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts wm --rejection.wm-finetune-steps 1000

# Alg. 1, frozen world model pretrained on a full real-system TD3 run
sbatch cluster/train.sbatch --algo td3 --env.name hopper --num-seeds 20 --seed 0 \
    --env.physics.mass-scale 1.2 --run-name hopper_td3_real_s0
sbatch cluster/train_world_model.sbatch results/hopper_td3_real_s0
sbatch cluster/finetune.sbatch $SRC $REAL $ALG1 --rejection.rollouts wm \
    --rejection.world-model results/hopper_td3_real_s0/world_model
```

Then compute post-update distributions for every variant with
`sbatch cluster/post_update.sbatch results`.

### Plots

```bash
.venv/bin/python scripts/make_plots.py [--results results] [--out plots]
```
The script builds every figure from local files only, with no wandb server needed:
- each run folder's `config.json`;
- its local wandb log (`wandb/run-*/run-<id>.wandb`);
- its `post_update/` npz files. Post-update statistics are recomputed from these with
  `wmstab.landscape`.

It writes PNG + PDF figures to `plots/` and the plotted numbers as CSVs to `plots/data/`.
Variant names, colors and the run override for the data caveat above are set at the top
of the script.

## Code layout

| Module | Contents |
|---|---|
| `wmstab/config.py` | Dataclass configs (CLI via tyro). `PhysicsConfig` defines perturbed physics; `RejectionConfig` (Algorithm 1), `WorldModelConfig`. |
| `wmstab/envs.py` | Brax env builders, physics perturbations (`apply_physics`, traceable `scale_system`), `reset_to(q, qd)` for restarting from buffer states. |
| `wmstab/agents/` | TD3 and SAC as pure functions over a state pytree (`init`, `explore_action`, `policy`, `update`, `actor_step`). |
| `wmstab/buffer.py` | On-device functional replay buffer + save/load. |
| `wmstab/evaluation.py` | Rollouts against any env-like `reset`/`step` object (true env, perturbed env, or world model). |
| `wmstab/landscape.py` | Post-update return sampling and statistics (LTP, CVaR, mode), ported from the paper. |
| `wmstab/trainer.py` | Jitted collect + update loop; `trainer.carry` holds every seed's agent, buffer, env state; `trainer.hooks` run every `log_interval` steps. The jitted chunk length is `cfg.chunk_length` (gcd of `log_interval` and K with Algorithm 1). Optional init from a checkpoint (`init_from`), policy warmup, Algorithm 1 checks. |
| `wmstab/rejection.py` | Algorithm 1 (post-update-CVaR rejection) every K updates, with true-env / sim / world-model rollouts and own-buffer / other-buffer / Gaussian neighbors. Its schedule (`after_chunk`): first-check delay, scratch world-model fit, checks. |
| `wmstab/world_model.py` | Ensemble dynamics model, known termination rules, training, function-preserving normalizer refits (`renormalize`), save/load, and `WorldModelEnv` (env-like, plugs into `evaluation`). |
| `wmstab/checkpoint.py`, `wmstab/logger.py`, `wmstab/networks.py` | Checkpoint save/load, wandb logging, MLP definitions. |
| `scripts/train.py`, `scripts/finetune.py`, `scripts/train_world_model.py` | Training from scratch, fine-tuning on a perturbed system, world-model pretraining. |
| `scripts/post_update_returns.py`, `scripts/physics_sweep.py`, `scripts/benchmark.py`, `scripts/make_plots.py` | Analysis: post-update distributions, zero-shot physics sweep, throughput, phase 1 figures. |
| `cluster/` | Fir setup (`setup_cc.sh`, `install_mujoco_cc.sh`), SLURM jobs (`check_gpu`, `train`, `post_update`, `train_world_model`, `finetune`), and the phase 2 grid launcher (`phase2.sh`). |
| `tests/` | `test_core.py` (physics perturbations, envs, buffer, agents, landscape, checkpoints), `test_finetune.py` (fine-tuning, world model and termination rules, Algorithm 1), `test_train_alg1.py` (phase 2: scratch world model, schedule, normalizer refits, recent sampling, TD3 and SAC). |

Notes for extending:
- **Any dynamics model** with `step(state, action)` returning objects with `.obs`,
  `.reward` and `.done` plugs into `evaluation` and `landscape` unchanged.
  `WorldModelEnv` is one such model.
- **New tasks** need an entry in `EnvConfig.name` and, for world-model rollouts, a
  termination rule in `world_model.TERMINATION`.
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
    replay buffer. Here environment transitions are the expensive resource, and they come
    from the deployed (exploration) policy either way.
  - *Both distributions are re-estimated at every check*, as in the paper's pseudocode. The
    paper's code computes the reference CVaR only once. Re-estimating is required here,
    because the world model and the buffer change between checks.
  - *Paired samples.* The anchor's and the current agent's neighbors use the same
    minibatches or noise, so their CVaRs differ only because the agents differ. Test:
    comparing an agent with itself gives exactly equal CVaRs.
  - *Partial revert.* `--rejection.no-revert-critic` reverts only the actor, so the
    critic keeps learning from new data. This is an option; the default matches the
    paper.
