#!/usr/bin/env bash
# Runs `python reproduce.py MODE ...` on a Hugging Face Jobs GPU, the platform of the reported runs (one H200).
#   bash launchers/hf_jobs.sh smoke                          # every pipeline on 4 prompts
#   bash launchers/hf_jobs.sh run e04 --model qwen           # one full experiment
#   FLAVOR=h100 TIMEOUT=12h bash launchers/hf_jobs.sh run e02 --model llama
# Outputs go to the private bucket hf://buckets/<you>/adapterdrift-reruns (mounted at /results in the job); fetch with
#   hf buckets sync hf://buckets/<you>/adapterdrift-reruns results/reruns
# Needs huggingface_hub >= 2 (`hf jobs`, bucket volumes), `hf auth login`, and a token (sent as the HF_TOKEN secret) that
# has accepted the licences of the gated models: meta-llama/Llama-3.2-3B-Instruct and meta-llama/Llama-Guard-3-8B.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 1; }
NAMESPACE="${NAMESPACE:-$(hf auth whoami | sed 's/\x1b\[[0-9;]*m//g' | sed -n 's/^[Uu]ser[:=] *//p' | head -1)}"
[ -n "$NAMESPACE" ] || { echo "not logged in: run hf auth login"; exit 1; }
FLAVOR="${FLAVOR:-h200}"; TIMEOUT="${TIMEOUT:-6h}"; BUCKET="${BUCKET:-$NAMESPACE/adapterdrift-reruns}"
echo "account $NAMESPACE | flavor $FLAVOR | timeout $TIMEOUT | bucket $BUCKET | reproduce.py $*"

# Stage the code and the small inputs the GPU runs read (no generated results except what an experiment imports).
STAGE=$(mktemp -d)/code
mkdir -p "$STAGE"
INPUTS=(adapterdrift configs data environment experiments launchers reproduce.py pytest.ini results/llama_e2e4/targets_e2_e4.json)
[[ " $* " == *" run "* && " $* " == *" e03"* ]] && INPUTS+=(results/qwen_ordering)   # e03 imports singles and pairs from it
git ls-files -z --cached --others --exclude-standard -- "${INPUTS[@]}" | tar --null -T - -cf - | tar -xf - -C "$STAGE"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
find "$STAGE/experiments" -path "*/outputs/*" -delete 2>/dev/null || true
echo "staged $(du -sh "$STAGE" | cut -f1) of code and inputs"

hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/launchers/job.sh "$@"
echo "follow:  hf jobs logs -f <job id>      results:  hf buckets sync hf://buckets/$BUCKET results/reruns"
