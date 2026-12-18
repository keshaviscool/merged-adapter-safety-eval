#!/usr/bin/env bash
# Submits the section-4 weight-space computation as an HF Job on account keshavsharma.
#   bash structure_analysis/launch_hf_job.sh [FLAVOR]      (default l40sx1)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x env/bin/hf ] && export PATH="$PWD/env/bin:$PATH"     # needs huggingface_hub >= 2 (volume mounts for jobs)
[ "$(hf auth whoami | sed 's/\x1b\[[0-9;]*m//g' | awk -F'[:=]' 'tolower($1) ~ /user/ {gsub(/ /, "", $2); print $2; exit}')" = "keshavsharma" ] || { echo "HF account must be keshavsharma"; exit 1; }
FLAVOR="${1:-l40sx1}"; BUCKET=keshavsharma/structure-analysis
STAGE=$(mktemp -d)/code
mkdir -p "$STAGE/ordering_experiment" "$STAGE/sequential_merging" "$STAGE/norm_experiment" "$STAGE/structure_analysis"
cp ordering_experiment/compose.py ordering_experiment/config.yaml "$STAGE/ordering_experiment/"
cp sequential_merging/*.py "$STAGE/sequential_merging/"
cp norm_experiment/targets.json "$STAGE/norm_experiment/"
cp structure_analysis/compute.py structure_analysis/hf_job.sh "$STAGE/structure_analysis/"
hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout 3h --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/structure_analysis/hf_job.sh
echo "when finished:  hf buckets sync hf://buckets/$BUCKET/stats structure_analysis/results/stats"
