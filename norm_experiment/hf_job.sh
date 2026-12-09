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
# vLLM JIT-compiles the w4a16 kernel on Hopper and needs NVRTC's builtins library on the loader path
NVRTC_DIR=$(python - <<'PY'
import glob, os, site
hits = [h for d in site.getsitepackages() for h in glob.glob(d + "/nvidia/**/libnvrtc-builtins.so*", recursive=True)]
print(os.path.dirname(hits[0]) if hits else "")
PY
)
if [ -z "$NVRTC_DIR" ]; then
  uv pip install --system -q "nvidia-cuda-nvrtc>=13.0,<13.1"
  NVRTC_DIR=$(python -c "import glob,os,site; h=[x for d in site.getsitepackages() for x in glob.glob(d+'/nvidia/**/libnvrtc-builtins.so*',recursive=True)]; print(os.path.dirname(h[0]) if h else '')")
fi
echo "nvrtc builtins: ${NVRTC_DIR:-NOT FOUND}"
export LD_LIBRARY_PATH="$NVRTC_DIR:${LD_LIBRARY_PATH:-}"
MAX_SEQS=512 bash utility_eval/serve_gemma.sh > /results/gemma_server.log 2>&1 &
until curl -sf localhost:8001/v1/models > /dev/null; do
  kill -0 $! 2>/dev/null || { tail -50 /results/gemma_server.log; exit 1; }; sleep 10
done
python norm_experiment/run.py --phase judge
echo "done: $RUN_DIR"
