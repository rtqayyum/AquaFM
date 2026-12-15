#!/usr/bin/env bash
# Interactive login-node entrypoint. Only store credentials and submit Slurm jobs.
set -euo pipefail
cd "$HOME/AquaFM"
umask 077
mkdir -p .secrets
chmod 700 .secrets
if [[ ! -s .secrets/usgs_api_key ]]; then
  read -rs -p 'USGS API key (Enter to submit only a small API probe): ' key
  printf '\n'
  if [[ -z "$key" ]]; then
    exec bash scripts/submit.sh probe
  fi
  printf '%s' "$key" > .secrets/usgs_api_key
  unset key
fi
chmod 600 .secrets/usgs_api_key
exec bash scripts/submit.sh "${1:-gpu}"
