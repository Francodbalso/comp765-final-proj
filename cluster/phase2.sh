#!/bin/bash
# Phase 2 grid: {envs} x {td3, sac} x {baseline, Algorithm 1 oracle, Algorithm 1 scratch WM},
# trained from scratch, one SLURM job (20 vmapped seeds) per cell.
#
#   bash cluster/phase2.sh                 # print the sbatch commands
#   bash cluster/phase2.sh --submit        # submit them
#   ENVS=hopper ALGOS=td3 VARIANTS="baseline wm" DELAY=0 bash cluster/phase2.sh --submit
#   bash cluster/phase2.sh --submit --rejection.tolerance 0.05    # extra args go to every job
#
# Settings (environment variables):
#   ENVS, ALGOS, VARIANTS   the grid (VARIANTS from: baseline real wm)
#   STEPS=200000            env steps per seed (buffer capacity = STEPS, nothing is dropped)
#   K=500                   Algorithm 1 check interval
#   DELAY=20000             env steps after the warmup before Algorithm 1 starts (a multiple
#                           of K). The scratch world model is fit on all data at its end.
#                           Applied to the oracle too, so the two Alg. 1 variants differ only
#                           in the rollout model.
#   WM_FT=1000              WM fine-tuning steps before each check
#   RECENT=0                1: bias WM fine-tuning toward recent transitions
#   SEED=0 SEEDS=20
#
# Time limits come from phase 1 check timings (H100 3g.40gb, 20 seeds): one check takes
# ~14 s with WM rollouts, ~46 s with hopper oracle rollouts and ~128 s with walker2d oracle
# rollouts. At 200k steps and K=500 there are up to 380 checks: ~1.5 h (WM), ~5 h (hopper
# oracle), ~14 h (walker2d oracle). halfcheetah never terminates, so its oracle is assumed
# as slow as walker2d's. Override with TIME_BASELINE, TIME_WM, TIME_REAL_<env>.
set -euo pipefail

SUBMIT=0
if [[ "${1:-}" == "--submit" ]]; then SUBMIT=1; shift; fi
EXTRA=("$@")

# ENVS=${ENVS:-"hopper walker2d halfcheetah"}
# ALGOS=${ALGOS:-"td3 sac"}
# VARIANTS=${VARIANTS:-"baseline real wm"}
ENVS=${ENVS:-"walker2d"}
ALGOS=${ALGOS:-"td3"}
VARIANTS=${VARIANTS:-"baseline real wm"}
STEPS=${STEPS:-200000}
K=${K:-500}
DELAY=${DELAY:-20000}
WM_FT=${WM_FT:-1000}
RECENT=${RECENT:-0}
SEED=${SEED:-0}
SEEDS=${SEEDS:-20}

TIME_BASELINE=${TIME_BASELINE:-03:00:00}
TIME_WM=${TIME_WM:-08:00:00}
TIME_REAL_hopper=${TIME_REAL_hopper:-12:00:00}
TIME_REAL_walker2d=${TIME_REAL_walker2d:-24:00:00}
TIME_REAL_halfcheetah=${TIME_REAL_halfcheetah:-24:00:00}

# Checkpoints every 25k steps (for post_update.sbatch); the final step is always saved.
CKPTS=$(seq 25000 25000 $((STEPS - 1)) | tr '\n' ' ')
ALG1=(--rejection.enabled --rejection.interval "$K" --rejection.first-check-delay "$DELAY")
WM_ARGS=(--rejection.rollouts wm --rejection.wm-init scratch --rejection.wm-finetune-steps "$WM_FT")
if [[ $RECENT == 1 ]]; then WM_ARGS+=(--rejection.wm-recent-sampling); fi

for env in $ENVS; do
  for algo in $ALGOS; do
    for variant in $VARIANTS; do
      common=(--algo "$algo" --env.name "$env" --num-seeds "$SEEDS" --seed "$SEED"
              --total-steps "$STEPS" --buffer-capacity "$STEPS" --eval-interval 5000
              --checkpoint-steps $CKPTS --wandb.group "phase2_${env}" --wandb.tags phase2)
      case "$variant" in
        baseline) args=(); time=$TIME_BASELINE ;;
        real)     args=("${ALG1[@]}" --rejection.rollouts real)
                  var="TIME_REAL_${env}"; time=${!var} ;;
        wm)       args=("${ALG1[@]}" "${WM_ARGS[@]}"); time=$TIME_WM ;;
        *) echo "unknown variant: $variant" >&2; exit 1 ;;
      esac
      cmd=(sbatch --time="$time" --job-name="p2-${env}-${algo}-${variant}"
           cluster/train.sbatch "${common[@]}" ${args[@]+"${args[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})
      echo "${cmd[*]}"
      if [[ $SUBMIT == 1 ]]; then "${cmd[@]}"; fi
    done
  done
done
