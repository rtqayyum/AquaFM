#!/usr/bin/env bash
# Run on the local workstation from a verified clone. Uploads committed source only.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in --cpu) mode=cpu ;; --gpu) mode=gpu ;; *) echo 'Usage: bash launch.sh --cpu|--gpu USER@HOST /home/USER/AquaFM'; exit 2;; esac
remote="${2:?SSH destination required}"; root="${3:?Absolute remote project root required}"
[[ "$remote" =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+$ && "$root" =~ ^/[A-Za-z0-9._/-]+/AquaFM$ && "$root" != *..* ]] || { echo 'Unsafe SSH destination or project root'; exit 1; }
for exe in git ssh rsync; do command -v "$exe" >/dev/null || { echo "Missing $exe"; exit 1; }; done
# Only the committed source is sent. Do not transfer local secrets or outputs.
commit=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo 'Tracked source modified; commit or restore before launch'; exit 1; }
# Explicitly authorize a reviewed upgrade from one exact installed commit only.
upgrade="${AQUAFM_UPGRADE_FROM:-}"
if [[ -n "$upgrade" ]]; then
  [[ "$upgrade" =~ ^[a-f0-9]{40}$ ]] && git merge-base --is-ancestor "$upgrade" "$commit" || { echo 'Invalid upgrade base commit'; exit 1; }
fi
# Slurm may only be on PATH after the site's interactive login initialization.
# Allocate a tty for login setup, then exec a noninteractive Bash for strict errors.
remote_login() {
  local cmd="$1" login_cmd
  printf -v login_cmd 'exec bash -c %q' "$cmd"
  ssh -tt "$remote" "bash -ilc $(printf '%q' "$login_cmd")"
}
remote_login "set -euo pipefail; for exe in squeue sinfo sbatch; do command -v \$exe >/dev/null || { echo \"Missing Slurm command \$exe after login initialization\" >&2; exit 1; }; done; test '$root' = \"\$HOME/AquaFM\"; mkdir -p '$root/logs' '$root/outputs' '$root/.secrets'; chmod 700 '$root/.secrets'; active=\$(squeue -h -u \"\$(id -un)\" -o '%j'); if grep -Eq '^AquaFM_(DataAudit|CPU_Pilot|Backbone|Research|Probe|GPUPrep|Report)$' <<< \"\$active\"; then echo 'AquaFM jobs are active; refusing upload'; exit 1; fi; if test -f '$root/version.txt'; then installed=\$(cat '$root/version.txt'); if test \"\$installed\" != '$commit'; then test -n '$upgrade' && test \"\$installed\" = '$upgrade' || { echo 'Different code version already installed; review before updating'; exit 1; }; echo 'Reviewed AquaFM source upgrade authorized'; fi; elif test -f '$root/Batch'; then echo 'Unmanaged existing Batch; refusing overwrite'; exit 1; fi"
# Stage only Git-tracked allowlisted source, no user data or external paths.
stage=$(mktemp -d); trap 'rm -rf -- "$stage"' EXIT
# Archive a known commit, not the working tree.
git archive "$commit" .gitignore README.md VALIDATION.txt requirements.txt Batch BatchGPU launch.sh aquafm configs scripts tests | tar -x -C "$stage"
rsync -az --progress "$stage/" "$remote:$root/"
remote_login "set -e; printf '%s\\n' '$commit' > '$root/version.txt'; cd '$root'; bash scripts/submit.sh '$mode'"
