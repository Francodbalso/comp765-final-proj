#!/bin/bash
# Train on a Compute Canada GPU node. Any arguments are forwarded to scripts/train.py:
#   sbatch cluster/train.sbatch --algo td3 --env.name hopper --num-seeds 10
#
# Compute nodes have no internet, so wandb logs offline. Upload afterwards from a login node:
#   wandb sync $SCRATCH/wmstab/runs/<run_name>/wandb/offline-run-*
#SBATCH --account=def-dprecup
#SBATCH --job-name=wmstab-train
# Fir requires a GPU model. A 3/7 MIG slice of an H100 (40 GB) is plenty for small
# MLP agents + vmapped seeds and queues faster than a full card. Override with e.g.
#   sbatch --gpus-per-node=h100:1 ...   (full H100) or nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outs/%x-%j.out
#SBATCH --error=outs/%x-%j.err
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.12
source ".venv/bin/activate"


OUT_DIR=${OUT_DIR:-$SCRATCH/wmstab/runs}
mkdir -p "$OUT_DIR"

python scripts/train.py --out-dir "$OUT_DIR" --wandb.mode offline "$@"
