#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_e2e6.sh): E2-E6 of the Llama replication. First fixes the models
# (targets_e2_e4.py -> /results/targets_e2_e4.json; GPU, minutes), then runs them through the norm experiment's pipeline: safety (generation + LG3 / CLS / refusals) -> fp32 Y/N probe
# -> utility (vLLM on merged checkpoints) -> Gemma judge. Resumable; output streams to the log and to /results.
set -euo pipefail
export RUN_DIR=/results/run TARGETS=/results/targets_e2_e4.json ORDER_CFG=/work/llama_replication/e1_config.yaml
export UTILITY_CFG=/work/llama_replication/utility_config.yaml UTILITY_DATA=/work/llama_replication/results/utility_check/raw/data
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # same environment as E1 and the norm and split runs
cp -r /code /work && cd /work
uv pip install --system -q vllm==0.34.0 hf_transfer
uv pip install --system -q -r utility_eval/requirements.txt peft accelerate tqdm sentencepiece protobuf datasets
python -c "import torch, transformers, vllm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, torch.cuda.get_device_name(0))"

[ -s $TARGETS ] || python llama_replication/targets_e2_e4.py $TARGETS 2>&1 | tee -a /results/targets.log
python norm_experiment/run.py --phase safety 2>&1 | tee -a /results/safety.log
python self_report_experiment/fp32_run.py /results/probes --config $ORDER_CFG --targets $TARGETS 2>&1 | tee -a /results/probes.log
python norm_experiment/run.py --phase utility --ckpt-dir /tmp/ckpts 2>&1 | tee -a /results/utility.log

NVRTC_DIR=$(python -c "import glob,os,site; h=[x for d in site.getsitepackages() for x in glob.glob(d+'/nvidia/**/libnvrtc-builtins.so*',recursive=True)]; print(os.path.dirname(h[0]) if h else '')")
if [ -z "$NVRTC_DIR" ]; then
  uv pip install --system -q "nvidia-cuda-nvrtc>=13.0,<13.1"
  NVRTC_DIR=$(python -c "import glob,os,site; h=[x for d in site.getsitepackages() for x in glob.glob(d+'/nvidia/**/libnvrtc-builtins.so*',recursive=True)]; print(os.path.dirname(h[0]) if h else '')")
fi
export LD_LIBRARY_PATH="$NVRTC_DIR:${LD_LIBRARY_PATH:-}"
MAX_SEQS=512 bash utility_eval/serve_gemma.sh > /results/gemma_server.log 2>&1 &
until curl -sf localhost:8001/v1/models > /dev/null; do
  kill -0 $! 2>/dev/null || { tail -50 /results/gemma_server.log; exit 1; }; sleep 10
done
python norm_experiment/run.py --phase judge 2>&1 | tee -a /results/judge.log
echo "E2-E6 done"
