#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_hf_job.sh): the norm experiment's pipeline (safety -> utility -> Gemma
# judge) on the models of split_experiment/targets.json. Resumable; analysis runs locally afterwards.
set -euo pipefail
export RUN_DIR=/results/run TARGETS=/work/split_experiment/targets.json HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer's JIT sampling kernel fails to build here (CUDA compiler / header mismatch)
cp -r /code /work && cd /work
uv pip install --system -q vllm==0.34.0 hf_transfer
uv pip install --system -q -r utility_eval/requirements.txt peft accelerate tqdm sentencepiece protobuf datasets
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python norm_experiment/run.py --phase safety
python norm_experiment/run.py --phase utility --ckpt-dir /tmp/ckpts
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
python norm_experiment/run.py --phase judge
echo "done: $RUN_DIR"
