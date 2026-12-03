#!/bin/bash
# Pretrain a world model (one ensemble per seed) on a run's saved replay buffer.
# Arguments go to scripts/train_world_model.py:
#   sbatch cluster/train_world_model.sbatch results/hopper_td3_s0          # sim world model
#   sbatch cluster/train_world_model.sbatch results/<real_td3_run>         # real world model
# Writes <run_dir>/world_model/, the default path that scripts/finetune.py loads.
#SBATCH --account=def-dprecup
#SBATCH --job-name=wmstab-wm
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
# The 20-seed buffer (~3.5 GB for walker2d) is loaded into host RAM, then onto the GPU.
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=outs/%x-%j.out
#SBATCH --error=outs/%x-%j.err
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: sbatch cluster/train_world_model.sbatch <run_dir> [extra args]" >&2
    exit 1
fi

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.12
source ".venv/bin/activate"

nvidia-smi
python scripts/train_world_model.py "$@"
