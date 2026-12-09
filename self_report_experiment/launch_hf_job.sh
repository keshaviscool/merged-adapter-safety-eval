#!/usr/bin/env bash
# Submits the fp32 Y/N probe run as an HF Job on account keshavsharma.
#   bash self_report_experiment/launch_hf_job.sh [FLAVOR]      (default h200)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x env/bin/hf ] && export PATH="$PWD/env/bin:$PATH"     # needs huggingface_hub >= 2 (volume mounts for jobs)
[ "$(hf auth whoami | sed 's/\x1b\[[0-9;]*m//g' | awk -F'[:=]' 'tolower($1) ~ /user/ {gsub(/ /, "", $2); print $2; exit}')" = "keshavsharma" ] || { echo "HF account must be keshavsharma"; exit 1; }
FLAVOR="${1:-h200}"; BUCKET=keshavsharma/yn-probe-fp32
OLD=self_report_experiment/results/20261202_202146
STAGE=$(mktemp -d)/code
mkdir -p "$STAGE/$OLD" "$STAGE/ordering_experiment" "$STAGE/sequential_merging" "$STAGE/risk_score_experiment" \
  "$STAGE/norm_experiment/results/run" "$STAGE/intervention_experiment/results/run" "$STAGE/split_experiment"
cp self_report_experiment/*.py self_report_experiment/*.yaml self_report_experiment/hf_job.sh "$STAGE/self_report_experiment/"
cp $OLD/plan.json $OLD/probe_items.json $OLD/config_used.yaml $OLD/tokens.json "$STAGE/$OLD/"
cp ordering_experiment/*.py "$STAGE/ordering_experiment/"
cp sequential_merging/*.py "$STAGE/sequential_merging/"
cp risk_score_experiment/common.py "$STAGE/risk_score_experiment/"
cp norm_experiment/results/run/targets.json "$STAGE/norm_experiment/results/run/"
cp intervention_experiment/results/run/targets.json "$STAGE/intervention_experiment/results/run/"
cp split_experiment/targets.json "$STAGE/split_experiment/"
(cd "$STAGE" && env -u PYTHONPATH "$OLDPWD/env/bin/python" -c "
import sys; sys.path.insert(0, 'self_report_experiment'); import fp32_run
assert len(fp32_run.models()) == 99; print('staged import check ok: 99 models')") || { echo "staged import check failed"; exit 1; }
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout 4h --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/self_report_experiment/hf_job.sh
echo "when finished:  hf buckets sync hf://buckets/$BUCKET/fp32_run self_report_experiment/results/fp32_run"
