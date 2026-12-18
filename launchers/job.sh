#!/usr/bin/env bash
# Inside an HF Job (submitted by hf_jobs.sh): installs the pinned GPU environment and runs reproduce.py; outputs to the
# mounted bucket (/results/<mode>/), so an interrupted job resumes when submitted again.
set -euo pipefail
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONHASHSEED=0
cp -r /code /work && cd /work
uv pip install --system -q -r environment/requirements.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python -c "import torch, transformers, vllm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__)"
MODE="$1"
python reproduce.py "$@" --out "/results/$MODE" 2>&1 | tee -a "/results/$MODE.log"
