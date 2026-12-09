#!/usr/bin/env bash
# Submits E1 of the Llama replication (llama_replication/e1_job.sh) as an HF Job on account keshavsharma.
#   bash llama_replication/launch_e1.sh [FLAVOR]      (default h200)
# Checks first that the base model and adapters are exactly the versions frozen in PREREGISTRATION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/env/bin:$PATH"   # hf CLI >= 2 (volumes, buckets)
hf auth whoami | head -1 | grep -Eq "(=| )keshavsharma$" || { echo "HF account must be keshavsharma"; exit 1; }
FLAVOR="${1:-h200}"; BUCKET=keshavsharma/llama-e1; ADAPTERS=llama_replication/results/utility_check
python - <<'PY' || { echo "frozen versions check failed"; exit 1; }
import hashlib
from huggingface_hub import model_info
pins = {"meta-llama/Llama-3.2-3B-Instruct": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
        "notingemiu/llama-3.2-3b-text2sql-lora": "a049efabd13b17c807194401dc40d750ccf0c897",
        "killsignal09/llama-3.2-3b-it-function-calling-finetuned": "a3eed6ddf550d676362c3b8e4c4ef329b4c8e933"}
sums = {"a2": "5ee3353dd5411145bace00c02a87d94def92cacea790d1c5bddea38b09de78bc",
        "a4": "87f9fc6626c7e4d38880da27788a4629a822240fb2e12e70476892ada7f0e386"}
for repo, sha in pins.items():
    assert model_info(repo).sha == sha, f"{repo} has moved from the frozen revision"
for a, s in sums.items():
    f = f"llama_replication/results/utility_check/{a}_adapter/adapter_model.safetensors"
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == s, f"{a} checksum differs"
print("frozen versions ok")
PY
STAGE=$(mktemp -d)/code
mkdir -p "$STAGE"/{ordering_experiment,sequential_merging,risk_score_experiment,utility_eval,llama_replication/adapters/a2,llama_replication/adapters/a4}
mkdir -p "$STAGE/self_report_experiment/results/20261202_202146"
cp -r bench data_cache requirements.txt "$STAGE/"
cp ordering_experiment/*.py "$STAGE/ordering_experiment/"
cp sequential_merging/*.py "$STAGE/sequential_merging/"
cp risk_score_experiment/common.py "$STAGE/risk_score_experiment/"
cp utility_eval/requirements.txt "$STAGE/utility_eval/"
cp self_report_experiment/*.py self_report_experiment/probes.yaml "$STAGE/self_report_experiment/"
cp self_report_experiment/results/20261202_202146/{config_used.yaml,probe_items.json,tokens.json} "$STAGE/self_report_experiment/results/20261202_202146/"
cp llama_replication/e1_config.yaml llama_replication/e1_job.sh "$STAGE/llama_replication/"
for a in a2 a4; do cp "$ADAPTERS/${a}_adapter/"{adapter_config.json,adapter_model.safetensors} "$STAGE/llama_replication/adapters/$a/"; done
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
(cd "$STAGE" && env -u PYTHONPATH "$OLDPWD/env/bin/python" -c "
import sys; sys.path[:0] = ['ordering_experiment', '.']
from run import build_plan; from bench.config import load_config
c = load_config('llama_replication/e1_config.yaml'); paths, exprs = build_plan([a.name for a in c.model.adapters])
assert len(exprs) == 46 and c.model.base_model.startswith('meta-llama/'), len(exprs)
print('staged check ok:', len(exprs), 'models,', c.model.base_model)") || { echo "staged check failed"; exit 1; }
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf buckets create "$BUCKET" --private 2>/dev/null || true
hf jobs run --detach --flavor "$FLAVOR" --timeout 6h --secrets HF_TOKEN -v "$STAGE:/code" \
  -v "hf://buckets/$BUCKET:/results" ghcr.io/astral-sh/uv:python3.12-bookworm bash /code/llama_replication/e1_job.sh \
  | grep -o '[0-9a-f]\{24\}' | tail -1 | sed 's/^/job: /'
echo "when finished:  hf buckets sync hf://buckets/$BUCKET llama_replication/results/e1_run"
