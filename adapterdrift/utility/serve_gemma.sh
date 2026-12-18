#!/usr/bin/env bash
# Serves the LLM judge (Gemma 4 31B-it, Google's official QAT 4-bit checkpoint, ~23 GB) with an OpenAI-compatible API.
# Fits one 48 GB GPU (L40S / A6000) or larger. Text only, thinking off (no <|think|> token is ever sent).
#   bash adapterdrift/utility/serve_gemma.sh   # then: python -m adapterdrift.utility.eval --phase judge (reproduce.py run --gemma does both)
# Env overrides: PORT (8001), GPU_UTIL (0.90), MAX_LEN (8192), MODEL.
set -euo pipefail
MODEL="${MODEL:-google/gemma-4-31B-it-qat-w4a16-ct}"
# vLLM JIT-compiles kernels with NVRTC; put the pip-installed libnvrtc-builtins on the library path (as in the HF Jobs).
NVRTC_DIR=$(python -c "import glob,os,site; h=[x for d in site.getsitepackages() for x in glob.glob(d+'/nvidia/**/libnvrtc-builtins.so*',recursive=True)]; print(os.path.dirname(h[0]) if h else '')")
[ -n "$NVRTC_DIR" ] || echo "libnvrtc-builtins not found; if vLLM fails to compile kernels: pip install 'nvidia-cuda-nvrtc>=13.0,<13.1'" >&2
export LD_LIBRARY_PATH="${NVRTC_DIR:+$NVRTC_DIR:}${LD_LIBRARY_PATH:-}"
exec vllm serve "$MODEL" \
  --served-model-name judge \
  --port "${PORT:-8001}" \
  --max-model-len "${MAX_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --max-num-seqs "${MAX_SEQS:-256}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' \
  --seed 0
