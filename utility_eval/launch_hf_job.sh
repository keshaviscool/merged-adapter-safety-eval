#!/usr/bin/env bash
# Submits the utility eval as an HF Job on one RTX PRO 6000 (96 GB, $2.75/h, billed to HF credits) and, when it
# finishes, copies the results into ./results.   Usage: bash utility_eval/launch_hf_job.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BUCKET="${BUCKET:-$(hf auth whoami | sed -n 's/^User=//p')/utility-eval}"
hf buckets create "$BUCKET" --private 2>/dev/null || true
JOB=$(hf jobs run --detach --flavor rtx-pro-6000 --timeout 3h --secrets HF_TOKEN \
  -v ./utility_eval:/code/utility_eval -v "hf://buckets/$BUCKET:/results" \
  ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/utility_eval/hf_job.sh | tail -1)
echo "job: $JOB   (logs: hf jobs logs $JOB)"
hf jobs wait "$JOB" || true
hf jobs logs "$JOB" | tail -60
mkdir -p results && hf buckets sync "hf://buckets/$BUCKET" results
