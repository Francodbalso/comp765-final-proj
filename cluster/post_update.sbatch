#!/bin/bash
# Post-update return distributions for every checkpoint of the run(s) in a results folder.
# The first argument is a run directory or a folder of run directories; any further
# arguments are forwarded to scripts/post_update_returns.py:
#   sbatch cluster/post_update.sbatch results/<run_name>
#   sbatch cluster/post_update.sbatch results --num-samples 500 --steps 450000 950000
#
# Raw returns are cached in <run_dir>/post_update/, so resubmitting the same command after
# a timeout only computes the missing checkpoints (and re-logs the rest to a new wandb run).
#SBATCH --account=def-dprecup
#SBATCH --job-name=wmstab-postupdate
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
# The 20-seed replay buffer (~3.5 GB for walker2d) is loaded into host RAM, then onto the GPU.
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=outs/%x-%j.out
#SBATCH --error=outs/%x-%j.err
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: sbatch cluster/post_update.sbatch <results_dir> [extra args]" >&2
    exit 1
fi

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.12
source ".venv/bin/activate"

nvidia-smi
python scripts/post_update_returns.py "$@"
