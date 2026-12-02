#!/bin/bash
# Builds the MuJoCo Python bindings from source into the active venv.
#
# Why: the Alliance wheelhouse has no `mujoco` wheel, and cluster pip refuses PyPI's
# manylinux binary wheels, so pip falls back to the source distribution. That build needs
# MUJOCO_PATH pointing at a MuJoCo binary release of the *same* version. The release's
# libmujoco.so is copied into the installed package, so nothing is needed at runtime.
#
# Run from the repo root with the venv active (setup_cc.sh does this for you).
set -euo pipefail

MJ_VER=${MJ_VER:-3.17.0}   # must match the mujoco pin in pyproject.toml
DEPS_DIR="$PWD/.deps"
MJ_DIR="$DEPS_DIR/mujoco-$MJ_VER"

module load cmake

if [ ! -f "$MJ_DIR/lib/libmujoco.so" ]; then
    mkdir -p "$DEPS_DIR"
    url="https://github.com/google-deepmind/mujoco/releases/download/$MJ_VER/mujoco-$MJ_VER-linux-x86_64.tar.gz"
    echo "Downloading $url"
    curl -fL "$url" | tar xz -C "$DEPS_DIR"
fi

export MUJOCO_PATH="$MJ_DIR"
export MUJOCO_PLUGIN_PATH="$MJ_DIR/bin/mujoco_plugin"
# The bindings always compile GLFW (used only by the interactive viewer, which we never
# use on the cluster). Its Wayland/X11 backends need display dev packages Fir lacks
# ("Failed to find wayland-scanner"), so build GLFW 3.4 with only its headless "null"
# platform. Simulation and the MJX/Brax code paths do not touch GLFW.
export MUJOCO_CMAKE_ARGS="-DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=OFF"

# Takes several minutes: CMake fetches and compiles pybind11/abseil (needs internet).
pip install "mujoco==$MJ_VER"
python -c "import mujoco; print('mujoco', mujoco.__version__, 'OK')"
