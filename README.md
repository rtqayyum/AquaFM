# AquaFM — research pilot v0.1

**Status: implementation pilot, not completed research.** Shared numerical forecasting across water quality variables and aquatic ecosystems, motivated by Zhang et al., Nature Communications 17, 7466 (2026), DOI `10.1038/s41467-026-73610-2`. Released reference code is reported at https://doi.org/10.5281/zenodo.19503648. Exact reference code parity has not been established. This repository implements a bounded USGS-only scientific pilot and raw-data acquisition for other providers. It does not claim the complete 11-cohort study has been performed. Do not treat smoke-test results as scientific results.

## One command on your Mac

Clone the source on your local workstation, not on a compute node. The repository is public: keep credentials, private cluster details, datasets and results out of Git. The launcher requires an SSH connection to the cluster and a root path equal to the remote account's `$HOME/AquaFM`. With your actual login and home path substituted:

```bash
git clone https://github.com/rtqayyum/AquaFM.git AquaFM
bash AquaFM/launch.sh --gpu USER@HPC_HOST /home/USER/AquaFM
```

Omit `--gpu` by passing `--cpu` instead for CPU-only execution. The launcher initializes an interactive HPC login shell for Slurm preflight and submission (SSH allocates a terminal), while rsync remains non-interactive. If Slurm is still unavailable, check `command -v squeue sinfo sbatch` after manually logging in. The launcher uploads the exact committed source, refuses overwriting a different installed code version unless explicitly authorized with `AQUAFM_UPGRADE_FROM=<exact installed commit SHA>`, and submits Slurm jobs via SSH. **No dataset downloads, environment setup, model downloads or training on login nodes.** It prints actual Slurm IDs on acceptance. Use the same commit for resume; do not change code while jobs are active. Existing files/results are never removed by the launcher.

## Data credentials and restrictions

A free USGS API key is now required for bulk acquisition: https://api.waterdata.usgs.gov/docs/ogcapi/keys/ . The pilot fails its data gate without a key; no synthetic replacement is permitted. V1 uses the combined-metadata endpoint with HUC, stream, parameter and continuous-value filters, per https://waterdata.usgs.gov/blog/api-v1-release/ . NEON requires an API token for downloads: https://data.neonscience.org/data-api/authentication/ . Store credentials only in permission-restricted HPC files, never Git or command lines. To enable credentials before first submission, run the following in Bash on your Mac:

```bash
ssh USER@HPC_HOST 'umask 077; mkdir -p /home/USER/AquaFM/.secrets'
read -rs -p 'USGS API key: ' KEY; printf '\n'; printf '%s' "$KEY" | ssh USER@HPC_HOST 'umask 077; cat > /home/USER/AquaFM/.secrets/usgs_api_key'; unset KEY
read -rs -p 'NEON API token: ' KEY; printf '\n'; printf '%s' "$KEY" | ssh USER@HPC_HOST 'umask 077; cat > /home/USER/AquaFM/.secrets/neon_api_token'; unset KEY
```

Those commands store credentials, not data. The data job fetches:

| Provider | Acquisition | Scientific training status |
|---|---|---|
| USGS | OGC continuous API, time-series inventory, HUC02/05/08/17, candidate parameter codes, 2023–2024, up to 8 candidate stream sites per code/cohort | Automated approved-only, strict no-qualifier pilot; eligibility gate |
| NEON | RELEASE-2026 expanded monthly ZIP archives, water quality, nitrate, temperature; 10 candidate sites | Raw archive only; needs token and schema/flags/depth/units audit |
| NTL-LTER | EDI packages knb-lter-ntl.129, .130, .5; first resolved revision pinned, EML and entities cached | Raw archive only; needs schema, depth, flag, time-zone audit |
| NOAA NERRS | Authorized HTTPS exports listed in `.secrets/noaa_downloads.json` as `[{"name":"file.csv","url":"https://authorized-export-url"}]` | Blocked by default; NCEI 0200366 restricted, CDMO web services require IP authorization; no fabricated replacement |

Sources: https://api.waterdata.usgs.gov/ogcapi/v1/collections ; https://data.neonscience.org/data-products/DP1.20288.001/RELEASE-2026 ; https://lter.limnology.wisc.edu/high-frequency-data/ ; https://www.ncei.noaa.gov/metadata/granule/geoportal/rest/metadata/item/NERRS-SWMP.0200366/html ; https://nerrsdata.org/webservices.cfm . No actual remote downloads verified during package creation. USGS data are a cached query snapshot, not an immutable agency release; raw pages, receipt hashes, site metadata and approved values are retained.

## HPC job structure

The project root is `$HOME/AquaFM/` (absolute paths are resolved on HPC); all scheduler log paths are absolute when using the submission script. The examples below use `/home/USER/AquaFM` as a placeholder. `scripts/submit.sh` reads `sinfo` limits for `longq` and optionally `gpuq`; requests advertised finite maximum (or 23h if unlimited). Account/QOS limits may be stricter. Queue names and hardware are user-provided, not independently verified. Default `Batch` header requests 40 tasks × 1 CPU, 23h, no GPU. `BatchGPU` requests 1 GPU + 4 CPUs for actual Transformer training. CUDA 12.4 PyTorch wheel is proposed; HPC GPU driver must support it. Module `anaconda3` must load successfully. If its Python is 3.10–3.12, the script uses a local venv; otherwise it creates a project-local Conda prefix with Python 3.11 and pip from conda-forge. Both branches verify Python compatibility and the interpreter prefix before installing packages. CPU/GPU environments are independent and all downloads run inside Slurm; compute-node internet access to package indexes is required. Dependencies and caches stay in project. No shared Conda modification or job cancellation.

| Job | Partition | Allocation | Dependency |
|---|---|---|---|
| AquaFM_DataAudit | longq | 4 × 1 CPU | None |
| AquaFM_CPU_Pilot | longq | 40 × 1 CPU | afterok:data audit |
| AquaFM_Backbone | gpuq | 1 GPU + 4 CPUs | afterok:data audit; optional |

Data job uses four shards: one serial USGS downloader across the four HUCs, plus NEON, NTL and NOAA workers. USGS requests are paced, respect retry-after, and do not use parallel bulk streams from the HPC. The raw V1 combined-metadata cache is separated from the old query cache. Training uses deterministic `srun` rank assignments, up to 40 CPU workers (33 configured CPU groups in v0.1; idle ranks exit). Experiments sharing pooled checkpoints execute as one group; the pooled stage is not trained separately per task. One GPU runs 36 configured groups serially, with resumable epoch checkpoints. Actual task count, time, RAM and VRAM depend on downloaded data; a pilot may require multiple allocations. No promise it fits a single wall time; resubmit after timeouts. Scheduler memory defaults are used until actual worker usage and site allocation rules can be profiled; OOM is reported as failure.

## Models and scientific controls

- Reference-inspired wavelet gating, three dilated convolutions (1,2,4), parallel GRUs (hidden 12), RMSNorm/FFN, numerical tokens and first two GPT-2 blocks. Pilot uses explicit two-level Haar wavelet within each history (not claimed to be original exact wavelet). Adaptation/evaluation use raw inputs in both branches. Attention weights freeze during S1 adaptation; unused vocabulary embedding removed from training. Qwen2.5-0.5B and SmolLM2-135M use matched block count, not matched parameters. GPT-2 random initialization controls for pretraining. Backbone revisions pinned at first download. Pretrained downloads/forward passes unverified locally.
- CPU controls: persistence, seasonal persistence with last-value fallback, LSTM, CNN, trend/encoder without LLM. GPU: GPT-2 pretrained/random, Qwen, SmolLM2. Chronos-2, TimesFM, PatchTST and broader baseline suite not implemented here.
- Four USGS cohorts, two source (C03,C04) and two target (C07,C08) for transfer, not the full six-to-five study. HUC holdout not verified watershed independence or cross-network holdout. No causal interpretation of attention.
- Full: 60% pooled train, 10% S1 adaptation, 10% validation, 20% held-out test; S3 first 70%. Few-shot: 10% pooled + 10% adaptation, S2/S3 20%, validation carved from allowed training blocks. Transfer: 10% source and 10% target, 90% held-out target evaluation; same-budget S3. No zero-shot in pilot. Chronological splits, per-station train-only min-max, no test fit/clipping, native-unit evaluation. Right-closed trailing bins; reject native cadence slower than 15 min, minimum 12 months/70% coverage, at least five nodes and complete windows. No invented observations; do not average native-unit MAE across variables.
- Three seeds, 5 epochs, 4096 train, 1024 validation and 2048 uniformly sampled test windows per task/split are explicit pilot limits. Lookback 12, one-step 15-min forecast, batch 16, Adam 1e-4. `configs/full.template.json` is a pending extension plan, not executable full study. Never select models by test metrics. All tasks use identical eligible label indices within regime. No statistical claims or publication acceptance guarantee.

## Monitoring and recovery

After the launcher prints actual IDs, from HPC login shell:

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES%30
sstat -j JOB_ID.batch --format=JobID,AveCPU,MaxRSS,MaxVMSize
sstat -a -j JOB_ID --format=JobID,AveCPU,MaxRSS,MaxVMSize
sacct -j JOB_ID --format=JobID,Elapsed,AllocCPUS,TotalCPU,MaxRSS
squeue -j JOB_ID -o '%.18i %.24j %.8T %.10M %.6D %R'
tail -f /home/USER/AquaFM/logs/AquaFM_DataAudit_JOB_ID.out
# Replace job name/ID for CPU or GPU job; errors use .err, rank files use _w0.out or _data0.out.
tail -f /home/USER/AquaFM/logs/AquaFM_CPU_Pilot_JOB_ID_w0.out
find /home/USER/AquaFM/results/pilot_v1/experiments -name done.json | wc -l
find /home/USER/AquaFM/results/pilot_v1/experiments -type f -name 'C*.json' | wc -l
grep -h 'COMPLETED\|EPOCH\|WORKER_FINISHED' /home/USER/AquaFM/logs/*_w*.out | tail -30
grep -RniE 'error|fatal|failed|traceback|oom|killed|timeout' /home/USER/AquaFM/logs/
```

`AveCPU` represents CPU time, not a percentage; estimate CPU efficiency from TotalCPU / (Elapsed × AllocCPUS). Step RSS more informative than only `.batch`. Failed/incomplete jobs do not publish complete status. Timeout may prevent final aggregation; individual metrics/checkpoints survive. Once jobs have stopped, resubmit from Mac (same code, no upload required):

```bash
ssh USER@HPC_HOST 'cd /home/USER/AquaFM && bash scripts/submit.sh gpu'
```

Use `cpu` if no GPU intended. Cached downloads and completed groups reused; interrupted training resumes from most recent saved epoch. After a successful audit, frozen task arrays reused. New data/config requires new run name and explicit review. To submit only acquisition manually after upload: `cd "$HOME/AquaFM" && mkdir -p logs && sbatch --job-name=AquaFM_DataAudit --ntasks=4 "$HOME/AquaFM/Batch" data` (23h header; verify queue limit or use launcher). Never cancel jobs outside this project.

## Outputs

- `data/raw/`: original downloads, provenance, checksums. `data/manifest/pilot_v1/`: provider status and frozen task arrays/manifests.
- `logs/`: separate scheduler/worker outputs/errors.
- `checkpoints/pilot_v1/`: pooled/task-specific atomic epoch checkpoints.
- `results/pilot_v1/data_audit.json` and `.md`: gate and blockers.
- `results/pilot_v1/experiments/`: per-task metrics, completed groups, failure records.
- `results/pilot_v1/cpu_summary.json`, `cpu_metrics.csv`, `cpu_report.md`; corresponding `gpu_*` when enabled.
- `figures/pilot_v1/`: CPU/GPU skill plot; `outputs/`: IDs and environment freeze.

## Before confirmatory research

Review reference code parity on at least one public traffic benchmark; confirm four network downloads/schema adapters; verify no colocated stations or watershed overlap; audit eligibility/coverage and freeze the 11-cohort inventory. Implement remaining full-protocol experiments, external forecasting baselines, cross-network/parameter transfer, horizons, uncertainty, parameter/FLOP matching, extreme events and paired block bootstrap. Do not turn pilot results into paper claims. GPU and cluster validation remain to be done.

## Local validation

Apply `bash -n` individually to Batch, BatchGPU, launch.sh and scripts/*.sh. Run `python -m compileall -q aquafm tests` and `python -m unittest discover -s tests -v`. Synthetic integration tests generate data only in a temporary directory and explicitly label it synthetic. They do not access datasets, authenticate to HPC, download pretrained weights, or establish real accuracy.

## Interactive HPC start and bounded API preflight

After deploying the current source, log into the ordinary HPC login shell (the site-specific Slurm initialization may be unavailable to remote commands). Run `cd ~/AquaFM && bash scripts/start.sh gpu`. If the project-local USGS key is missing, enter it at the hidden prompt; pressing Enter instead submits only `AquaFM_Probe`, one CPU in shortq, using the advertised maximum queue time. This probe checks at most four small metadata responses and three small observation responses. It does not download a bulk dataset, follow pagination, or run training. Diagnostic reports are separate from training data. After obtaining a key, repeat the start command once no AquaFM jobs are active. A full data job runs the bounded preflight before bulk acquisition; an HTTP/schema failure stops it, while an empty/inconclusive small sample defers eligibility to the existing real-data audit. Training remains dependent on successful data audit. `bash scripts/status.sh` prints project-only Slurm status, latest submission and preflight reports, receipt counts, and experiment completion counts. No key is printed or committed.

NTL-LTER access remains blocked without authentication: EDI requires sign-in for all repository REST API access effective July 30, 2026 (https://www.edirepository.org/news/news-grid). Obtain authorized EDI access before attempting NTL bulk downloads. EDI API-key integration and NTL schema harmonization remain unimplemented; NEON and NOAA credentials/access remain separate requirements. This update does not expand the scientific scope beyond the USGS pilot.

## GPU array workflow
The pilot submits data audit, CPU benchmark, GPU preparation, GPU array (one experiment group per index, concurrency `%1`), and a final report in one invocation. GPU weights are pinned and cached before array execution. Each array index has its own Slurm log and experiment checkpoint. The report runs after both training branches terminate and can report incomplete results. This remains a pilot, not the full 11-cohort study. Do not update source during active AquaFM jobs. After interruption inspect `run.lock.d/owner.json` and confirm the owning job is terminated before removing a stale directory lock. No automatic lock deletion or job cancellation is performed. Array retries require the same code/config/manifest and no active duplicate group.
