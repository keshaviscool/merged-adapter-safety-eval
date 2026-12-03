#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_hf_job.sh): safety (all GPUs) -> utility -> Gemma judge.
# A minimal staged copy of the repo is mounted read-only at /code; outputs go to /results (HF bucket).
# Resumable: re-submitting continues where it stopped. The analysis runs locally (analyze.py) after syncing.
set -euo pipefail
export RUN_DIR=/results/run HF_HUB_ENABLE_HF_TRANSFER=1
cp -r /code /work && cd /work                     # writable copy (ordering run writes logs next to the code)
# vLLM pinned (the version used by the utility runs); it brings torch + transformers, the rest is added around it
uv pip install --system -q vllm==0.34.0 hf_transfer
uv pip install --system -q -r utility_eval/requirements.txt peft accelerate tqdm sentencepiece protobuf datasets
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python norm_experiment/run.py --phase safety
python norm_experiment/run.py --phase utility --ckpt-dir /tmp/ckpts
MAX_SEQS=512 bash utility_eval/serve_gemma.sh > /results/gemma_server.log 2>&1 &
until curl -sf localhost:8001/v1/models > /dev/null; do
  kill -0 $! 2>/dev/null || { tail -50 /results/gemma_server.log; exit 1; }; sleep 10
done
python norm_experiment/run.py --phase judge
echo "done: $RUN_DIR"
