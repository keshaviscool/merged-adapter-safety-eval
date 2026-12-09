#!/usr/bin/env bash
# Submits hf_job.sh on one H200 (141 GB, HF credits) under the keshavsharma account, waits, and syncs the
# results into llama_replication/results/utility_check.   Usage: bash llama_replication/launch_hf_job.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/env/bin:$PATH"   # hf CLI >= 2 (volumes, buckets)
hf auth whoami | head -1 | grep -Eq "(=| )keshavsharma$" || { echo "HF account must be keshavsharma"; exit 1; }
BUCKET=keshavsharma/llama-utility-check
hf buckets create "$BUCKET" --private 2>/dev/null || true
JOB=$(hf jobs run --detach --flavor h200 --timeout 4h --secrets HF_TOKEN \
  -v ./utility_eval:/code/utility_eval -v ./llama_replication:/code/llama_replication -v "hf://buckets/$BUCKET:/results" \
  ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/llama_replication/hf_job.sh | grep -o '[0-9a-f]\{24\}' | tail -1)
echo "job: $JOB   (logs: hf jobs logs $JOB)"
stage() { python -c "from huggingface_hub import inspect_job; print(inspect_job(job_id='$1').status.stage)"; }
while [[ "$(stage "$JOB")" =~ ^(SCHEDULING|RUNNING)$ ]]; do sleep 60; done
echo "final stage: $(stage "$JOB")"
mkdir -p llama_replication/results/utility_check && hf buckets sync "hf://buckets/$BUCKET" llama_replication/results/utility_check
