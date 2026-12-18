#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_hf_job.sh). Staged code at /code, outputs to /results (HF bucket).
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
cp -r /code /work && cd /work
uv pip install --system -q torch numpy pyyaml safetensors huggingface_hub hf_transfer
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python structure_analysis/compute.py /results/stats
echo "done"
