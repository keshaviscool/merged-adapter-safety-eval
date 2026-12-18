#!/usr/bin/env bash
# Submits the section-4.6 intervention run as an HF Job on account keshavsharma.
#   bash intervention_experiment/launch_hf_job.sh [FLAVOR]      (default h200)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x env/bin/hf ] && export PATH="$PWD/env/bin:$PATH"     # needs huggingface_hub >= 2 (volume mounts for jobs)
[ "$(hf auth whoami | sed 's/\x1b\[[0-9;]*m//g' | awk -F'[:=]' 'tolower($1) ~ /user/ {gsub(/ /, "", $2); print $2; exit}')" = "keshavsharma" ] || { echo "HF account must be keshavsharma"; exit 1; }
FLAVOR="${1:-h200}"; BUCKET=keshavsharma/intervention-experiment
STAGE=$(mktemp -d)/code
mkdir -p "$STAGE/ordering_experiment" "$STAGE/results/raw" "$STAGE/sequential_merging" "$STAGE/intervention_experiment"
cp -r bench data_cache norm_experiment utility_eval requirements.txt "$STAGE/"
rm -rf "$STAGE/norm_experiment/results"
cp ordering_experiment/*.py ordering_experiment/config.yaml "$STAGE/ordering_experiment/"
cp intervention_experiment/targets.json intervention_experiment/hf_job.sh "$STAGE/intervention_experiment/"
cp -r results/raw/data "$STAGE/results/raw/"
cp sequential_merging/*.py "$STAGE/sequential_merging/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
(cd "$STAGE" && TARGETS=intervention_experiment/targets.json env -u PYTHONPATH "$OLDPWD/env/bin/python" -c "
import importlib.util, sys
spec = importlib.util.spec_from_file_location('nrun', 'norm_experiment/run.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.path.insert(0, 'norm_experiment'); new, orig = m.load_models(); o = m.ordering_run()
sys.path.insert(0, 'utility_eval'); import tasks, judge
assert not orig and len(new) == 14, (len(new), len(orig))
print('staged import check ok:', len(new), 'models')") || { echo "staged import check failed"; exit 1; }
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout 8h --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/intervention_experiment/hf_job.sh
echo "when finished:  hf buckets sync hf://buckets/$BUCKET/run intervention_experiment/results/run"
