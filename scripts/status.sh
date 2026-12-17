#!/usr/bin/env bash
# Read-only diagnostics on login node; does not run experiments or print credentials.
set -euo pipefail
cd "$HOME/AquaFM"
printf '\n===== Installed revision =====\n'
cat version.txt 2>/dev/null || true
printf '\n===== Active AquaFM jobs =====\n'
squeue -h -u "$(id -un)" -o '%i %j %T %M %R' | awk '$2 ~ /^AquaFM_/ {print}'
printf '\n===== Most recent pipeline submission =====\n'
shopt -s nullglob
records=(outputs/submission_*.txt)
if ((${#records[@]})); then
  latest=$(ls -t -- "${records[@]}" | head -1)
  cat "$latest"
  ids=$(awk -F= '$2 ~ /^[0-9]+$/ {print $2}' "$latest" | paste -sd, -)
  if [[ -n "$ids" ]]; then
    sacct -j "$ids" --format=JobID,JobName%25,State,ExitCode,Elapsed,MaxRSS,AllocTRES%30
  fi
fi
printf '\n===== Latest API probe =====\n'
probes=(results/pilot_v1/api_preflight_*.json)
if ((${#probes[@]})); then cat "$(ls -t -- "${probes[@]}" | head -1)"; fi
printf '\n===== Dataset and experiment progress =====\n'
du -sh data/raw/ 2>/dev/null || true
printf 'Download receipts: '; find data/raw -type f -name '*.receipt.json' | wc -l
printf 'Completed experiment groups: '; find results/pilot_v1/experiments -type f -name done.json 2>/dev/null | wc -l || true
printf '\n===== Most recent logs =====\n'
logs=(logs/AquaFM_*.err logs/AquaFM_*.out)
if ((${#logs[@]})); then ls -lht -- "${logs[@]}" | sed -n '1,15p'; fi
if [[ -f results/pilot_v1/data_audit.md ]]; then cat results/pilot_v1/data_audit.md; fi

printf '\n===== Experiment failures (paths only) =====\n'
if [[ -d results/pilot_v1/experiments ]]; then find results/pilot_v1/experiments -name failure.json -print; fi
