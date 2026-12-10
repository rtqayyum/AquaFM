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
exec 8>"$AQUAFM_ROOT/.cache/env-$mode.lock"
flock 8
if [[ ! -x "$VENV/bin/python" ]]; then
  python -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Need Python 3.10–3.12 from cluster module"'
  python -m venv "$VENV"
fi
stamp="$(sha256sum requirements.txt | cut -d' ' -f1)-torch2.6.0-$TORCH_INDEX"
if [[ ! -f "$VENV/.ready" ]] || [[ "$(<"$VENV/.ready")" != "$stamp" ]]; then
  "$VENV/bin/python" -m pip install --index-url "$TORCH_INDEX" 'torch==2.6.0'
  "$VENV/bin/python" -m pip install -r "$AQUAFM_ROOT/requirements.txt"
  "$VENV/bin/python" -m pip check
  printf '%s\n' "$stamp" > "$VENV/.ready"
fi
"$VENV/bin/python" -c 'import sys; import numpy,pandas,requests,torch; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(__import__("os").environ["VENV"]).resolve()'
"$VENV/bin/python" -m pip freeze > "$AQUAFM_ROOT/outputs/environment_${mode}_${SLURM_JOB_ID}.txt"
flock -u 8
exec 8>&-
export PY="$VENV/bin/python"
