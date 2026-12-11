#!/usr/bin/env bash
# Sourced only on compute nodes. Never modify the cluster's shared Anaconda.
set -euo pipefail
export AQUAFM_ROOT="${AQUAFM_ROOT:-$HOME/AquaFM}"
[[ "$AQUAFM_ROOT" == "$HOME/AquaFM" ]] || { echo "Invalid project root"; exit 1; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Refusing environment setup outside Slurm'; exit 1; }
cd "$AQUAFM_ROOT"
mkdir -p logs results outputs figures data/raw data/manifest checkpoints tmp .cache .secrets .home
chmod 700 .secrets .home
# module is usually initialized by login shells; fallback for noninteractive site configuration.
if ! type module >/dev/null 2>&1; then
  for m in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
    if [[ -r "$m" ]]; then source "$m"; break; fi
  done
fi
module load anaconda3
export HOME="$AQUAFM_ROOT/.home" XDG_CACHE_HOME="$AQUAFM_ROOT/.cache" TMPDIR="$AQUAFM_ROOT/tmp/$SLURM_JOB_ID"
export PIP_CACHE_DIR="$AQUAFM_ROOT/.cache/pip" HF_HOME="$AQUAFM_ROOT/.cache/huggingface" TORCH_HOME="$AQUAFM_ROOT/.cache/torch" MPLCONFIGDIR="$AQUAFM_ROOT/.cache/matplotlib"
export CONDA_PKGS_DIRS="$AQUAFM_ROOT/.cache/conda-pkgs" CONDA_ENVS_PATH="$AQUAFM_ROOT/.cache/conda-envs" PYTHONPYCACHEPREFIX="$AQUAFM_ROOT/.cache/pycache" PYTHONNOUSERSITE=1 PYTHONPATH="$AQUAFM_ROOT" HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# Optional API keys are supplied through separate permission-restricted files, not Git.
if [[ -r "$AQUAFM_ROOT/.secrets/usgs_api_key" ]]; then export USGS_API_KEY="$(<"$AQUAFM_ROOT/.secrets/usgs_api_key")"; fi
if [[ -r "$AQUAFM_ROOT/.secrets/neon_api_token" ]]; then export NEON_API_TOKEN="$(<"$AQUAFM_ROOT/.secrets/neon_api_token")"; fi
mode="${1:-cpu}"
if [[ "$mode" == gpu ]]; then
  VENV="$AQUAFM_ROOT/.venv-gpu"
  # CUDA wheel requires a compatible NVIDIA driver. Override only after checking cluster driver.
  TORCH_INDEX="${AQUAFM_TORCH_GPU_INDEX:-https://download.pytorch.org/whl/cu124}"
else
  VENV="$AQUAFM_ROOT/.venv"
  TORCH_INDEX=https://download.pytorch.org/whl/cpu
fi
export VENV
# Protect setup from simultaneous jobs. No 'pip install --user' or shared conda modifications.
# Serialize both CPU and GPU setup, including the shared project Conda cache.
env_lock="$AQUAFM_ROOT/.cache/env-setup.lock.d"
deadline=$((SECONDS + 7200))
while ! mkdir "$env_lock" 2>/dev/null; do
  if [[ ! -d "$env_lock" ]] || (( SECONDS >= deadline )); then
    echo "Cannot acquire $env_lock; inspect owner and active jobs before recovery." >&2
    exit 1
  fi
  echo "Waiting for project-local environment lock: $env_lock"
  sleep 10
done
trap 'rm -f -- "$env_lock/owner.txt"; rmdir -- "$env_lock"' EXIT
printf 'host=%s pid=%s job=%s\n' "$(hostname)" "$$" "$SLURM_JOB_ID" > "$env_lock/owner.txt"
# The site module can provide an older Python. Bootstrap a compatible interpreter
# in a project-local Conda prefix instead of updating the shared installation.
compatible_python() {
  "$1" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,12)))' >/dev/null 2>&1
}
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Environment setup on $(hostname), mode=$mode, prefix=$VENV"
  python --version 2>&1 || true
  if compatible_python python; then
    python -m venv "$VENV"
  else
    echo 'Cluster Python is incompatible; creating project-local Python 3.11 with Conda.'
    command -v conda >/dev/null || { echo 'Conda executable not available after module load' >&2; exit 1; }
    export CONDA_AUTO_UPDATE_CONDA=false
    # The outer environment lock also protects the shared package cache.
    conda create --yes --prefix "$VENV" --override-channels --channel conda-forge --no-default-packages python=3.11 pip
  fi
fi
if ! compatible_python "$VENV/bin/python"; then
  echo "Invalid Python in $VENV; preserve that prefix and inspect before retrying." >&2
  exit 1
fi
"$VENV/bin/python" --version
# Confirm the interpreter belongs to this prefix BEFORE any package install.
"$VENV/bin/python" -c 'import os,sys; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(os.environ["VENV"]).resolve(), "Interpreter is not project-local"'
stamp="$(sha256sum requirements.txt | cut -d' ' -f1)-torch2.6.0-$TORCH_INDEX"
if [[ ! -f "$VENV/.ready" ]] || [[ "$(<"$VENV/.ready")" != "$stamp" ]]; then
  "$VENV/bin/python" -m pip install --index-url "$TORCH_INDEX" 'torch==2.6.0'
  "$VENV/bin/python" -m pip install -r "$AQUAFM_ROOT/requirements.txt"
  "$VENV/bin/python" -m pip check
  printf '%s\n' "$stamp" > "$VENV/.ready"
fi
"$VENV/bin/python" -c 'import sys; import numpy,pandas,requests,torch; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(__import__("os").environ["VENV"]).resolve()'
"$VENV/bin/python" -m pip freeze > "$AQUAFM_ROOT/outputs/environment_${mode}_${SLURM_JOB_ID}.txt"
rm -f -- "$env_lock/owner.txt"
rmdir -- "$env_lock"
trap - EXIT
export PY="$VENV/bin/python"
