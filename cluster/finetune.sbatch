#!/bin/bash
# Fine-tune a sim-trained run on the "real" system. Arguments go to scripts/finetune.py:
#   sbatch cluster/finetune.sbatch results/hopper_td3_s0 --physics.mass-scale 1.2
#   sbatch cluster/finetune.sbatch results/hopper_td3_s0 --physics.mass-scale 1.2 \
#       --rejection.enabled --rejection.rollouts real
# See the README ("Fine-tuning on the real system") for the four baselines' commands.
#
# Time: direct fine-tuning of 100k steps takes well under an hour. Each Algorithm 1 check
# costs about twice one checkpoint of post_update.sbatch (its "computed in Ns" line), times
# total_steps / interval checks. Raise --time (or the interval) accordingly.
#SBATCH --account=def-dprecup
#SBATCH --job-name=wmstab-finetune
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
# --rejection.perturbation sim_buffer loads the 20-seed sim buffer (~3.5 GB for walker2d).
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outs/%x-%j.out
#SBATCH --error=outs/%x-%j.err
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: sbatch cluster/finetune.sbatch <source_run_dir> [extra args]" >&2
    exit 1
fi

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.12
source ".venv/bin/activate"

nvidia-smi
python scripts/finetune.py "$@"
