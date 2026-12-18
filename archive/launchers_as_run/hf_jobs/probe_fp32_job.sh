#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_hf_job.sh): the Y/N probe in fp32 on CUDA over 94 models. Resumable.
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
cp -r /code /work && cd /work
uv pip install --system -q torch "transformers==5.22.2" safetensors pyyaml numpy hf_transfer
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
python self_report_experiment/fp32_run.py /results/smoke --smoke 2>&1 | tee /results/smoke.log      # 3 models x 14 items first
python self_report_experiment/fp32_run.py /results/fp32_run 2>&1 | tee -a /results/fp32_run.log
