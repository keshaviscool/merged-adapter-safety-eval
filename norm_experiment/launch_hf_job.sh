#!/usr/bin/env bash
# Submits the magnitude-vs-structure run as an HF Job on account keshavsharma and syncs the results back.
#   bash norm_experiment/launch_hf_job.sh [FLAVOR]      (default h200)
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(hf auth whoami | sed -n 's/^user=//Ip')" = "keshavsharma" ] || { echo "HF account must be keshavsharma"; exit 1; }
FLAVOR="${1:-h200}"; BUCKET=keshavsharma/norm-experiment
STAGE=$(mktemp -d)/code                                    # only what the job needs (no venv, no other results)
mkdir -p "$STAGE/ordering_experiment/results/20261117_045604" "$STAGE/results/raw"
cp -r bench data_cache norm_experiment utility_eval requirements.txt "$STAGE/"
cp ordering_experiment/*.py ordering_experiment/config.yaml "$STAGE/ordering_experiment/"
cp ordering_experiment/results/20261117_045604/plan.json "$STAGE/ordering_experiment/results/20261117_045604/"
cp -r results/raw/data "$STAGE/results/raw/"
mkdir -p "$STAGE/sequential_merging" && cp sequential_merging/*.py "$STAGE/sequential_merging/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
# import check of the staged copy (catches missing files before paying for a GPU)
(cd "$STAGE" && python -c "
import importlib.util, sys
spec = importlib.util.spec_from_file_location('nrun', 'norm_experiment/run.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.path.insert(0, 'norm_experiment'); new, orig = m.load_models(); o = m.ordering_run()
sys.path.insert(0, 'utility_eval'); import tasks, judge
print('staged import check ok:', len(new), 'new models,', len(orig), 'originals')") || { echo "staged import check failed"; exit 1; }
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout 10h --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/norm_experiment/hf_job.sh
echo "when finished:  hf buckets sync hf://buckets/$BUCKET/run norm_experiment/results/run && python norm_experiment/analyze.py norm_experiment/results/run"
