#!/bin/bash
# Verifies JAX sees the GPU, then benchmarks backends to choose one + seeds per job.
#SBATCH --account=def-dprecup
#SBATCH --job-name=wmstab-check
# Fir requires a GPU model. A 3/7 MIG slice of an H100 (40 GB) is plenty for small
# MLP agents + vmapped seeds and queues faster than a full card. Override with e.g.
#   sbatch --gpus-per-node=h100:1 ...   (full H100) or nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=outs/%x-%j.out
#SBATCH --error=outs/%x-%j.err
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.12
source ".venv/bin/activate"


nvidia-smi
python -c "import jax; print(jax.devices()); assert jax.default_backend() == 'gpu', 'JAX is not using the GPU'"
python scripts/benchmark.py --envs hopper walker2d --backends generalized mjx --num-seeds 1 5 10 20
