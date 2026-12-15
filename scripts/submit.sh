#!/usr/bin/env bash
# Login-node duties: mkdir, scheduler queries and sbatch only. No downloads or training.
set -euo pipefail
ROOT="${AQUAFM_ROOT:-$HOME/AquaFM}"
[[ "$ROOT" == "$HOME/AquaFM" ]] || { echo "Invalid project root"; exit 1; }
export AQUAFM_ROOT="$ROOT"
cd "$ROOT"
mkdir -p logs results outputs figures checkpoints data/raw data/manifest tmp .secrets
chmod 700 .secrets
mode="${1:-cpu}"
[[ "$mode" == cpu || "$mode" == gpu || "$mode" == probe ]] || { echo 'Usage: bash scripts/submit.sh [cpu|gpu|probe]'; exit 2; }
# Prevent submission races and duplicate jobs from this project; never cancel jobs.
submit_lock="$ROOT/outputs/submit.lock.d"
mkdir "$submit_lock" || { echo "Cannot acquire $submit_lock; inspect owner and active jobs before recovery." >&2; exit 1; }
trap 'rm -f -- "$submit_lock/owner.txt"; rmdir -- "$submit_lock"' EXIT
printf 'host=%s pid=%s\n' "$(hostname)" "$$" > "$submit_lock/owner.txt"
active=$(squeue -h -u "$(id -un)" -o '%j %i' | awk '$1 ~ /^AquaFM_(DataAudit|CPU_Pilot|Backbone|Research|Probe)$/ {print}')
if [[ -n "$active" ]]; then printf 'Existing AquaFM job(s); will not duplicate:\n%s\n' "$active"; exit 1; fi
queue_time() {
  local q="$1" lim
  lim=$(sinfo -h -p "$q" -o '%l' | sort -u)
  if [[ "$lim" == UNLIMITED || "$lim" == infinite ]]; then printf '23:00:00'; return; fi
  [[ "$lim" =~ ^([0-9]+-)?[0-9]+:[0-9]{2}:[0-9]{2}$ ]] || { printf 'Could not establish unique wall-time limit for %s: %s\n' "$q" "$lim" >&2; return 1; }
  printf '%s' "$lim"
}
if [[ "$mode" == probe ]]; then
  pt=$(queue_time shortq)
  j=$(sbatch --parsable --chdir="$ROOT" --output="$ROOT/logs/%x_%j.out" --error="$ROOT/logs/%x_%j.err" --job-name=AquaFM_Probe --partition=shortq --ntasks=1 --cpus-per-task=1 --time="$pt" "$ROOT/Batch" probe); probe_id=${j%%;*}
  [[ "$probe_id" =~ ^[0-9]+$ ]] || { echo "Invalid job ID $j"; exit 1; }
  printf 'probe=%s\n' "$probe_id" | tee "$ROOT/outputs/submission_${probe_id}.txt"
  printf 'API probe only (no bulk download or model training). Monitor: bash scripts/status.sh\n'
  exit 0
fi
ct=$(queue_time longq)
if [[ "$mode" == gpu ]]; then gt=$(queue_time gpuq); fi
j=$(sbatch --parsable --chdir="$ROOT" --output="$ROOT/logs/%x_%j.out" --error="$ROOT/logs/%x_%j.err" --job-name=AquaFM_DataAudit --partition=longq --ntasks=4 --cpus-per-task=1 --time="$ct" "$ROOT/Batch" data); data_id=${j%%;*}
[[ "$data_id" =~ ^[0-9]+$ ]] || { echo "Invalid job ID $j"; exit 1; }
printf 'Data audit job: %s (4 CPU tasks, %s)\n' "$data_id" "$ct"
j=$(sbatch --parsable --chdir="$ROOT" --output="$ROOT/logs/%x_%j.out" --error="$ROOT/logs/%x_%j.err" --job-name=AquaFM_CPU_Pilot --dependency="afterok:$data_id" --kill-on-invalid-dep=yes --partition=longq --ntasks=40 --cpus-per-task=1 --time="$ct" "$ROOT/Batch" cpu); cpu_id=${j%%;*}
[[ "$cpu_id" =~ ^[0-9]+$ ]] || { echo "Invalid job ID $j"; exit 1; }
printf 'CPU pilot job: %s (40 CPU tasks, %s)\n' "$cpu_id" "$ct"
gpu_id=""
if [[ "$mode" == gpu ]]; then
  j=$(sbatch --parsable --chdir="$ROOT" --output="$ROOT/logs/%x_%j.out" --error="$ROOT/logs/%x_%j.err" --dependency="afterok:$data_id" --kill-on-invalid-dep=yes --partition=gpuq --gres=gpu:1 --time="$gt" "$ROOT/BatchGPU"); gpu_id=${j%%;*}
  [[ "$gpu_id" =~ ^[0-9]+$ ]] || { echo "Invalid job ID $j"; exit 1; }
  printf 'Backbone job: %s (1 GPU, 4 CPU threads, %s)\n' "$gpu_id" "$gt"
fi
printf 'data=%s\ncpu=%s\ngpu=%s\n' "$data_id" "$cpu_id" "$gpu_id" | tee "$ROOT/outputs/submission_${data_id}.txt"
printf 'Monitor: squeue -u %s\n' "$(id -un)"
