#!/bin/bash
# One-time environment setup on a Compute Canada / Alliance login node (has internet).
#   cd ~/path/to/comp765-final-proj && bash cluster/setup_cc.sh
# Override the venv location with VENV=/some/path bash cluster/setup_cc.sh
set -euo pipefail

module load StdEnv/2023 python/3.12

python -m venv ".venv"
source ".venv/bin/activate"
pip install --upgrade pip

# Packages come from the Alliance wheelhouse (pip there cannot use PyPI binary wheels).
# Versions are pinned in pyproject.toml to ones the wheelhouse has (see `avail_wheels`).
# mujoco is not in the wheelhouse: build it from source first (see that script).
source cluster/install_mujoco_cc.sh   # sourced so `module` and the venv carry over
pip install -e ".[cuda,dev]"

python -c "import jax, brax; print('jax', jax.__version__, '| brax', brax.__version__)"
mkdir -p outs   # SLURM job logs (outs/<job-name>-<job-id>.out/.err); must exist before sbatch
echo "Done. Activate with: module load StdEnv/2023 python/3.12 && source .venv/bin/activate"
echo "Then verify the GPU from a compute node: sbatch cluster/check_gpu.sbatch"
