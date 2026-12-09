#!/usr/bin/env bash
# Serves the LLM judge (Gemma 4 31B-it, Google's official QAT 4-bit checkpoint, ~23 GB) with an OpenAI-compatible API.
# Fits one 48 GB GPU (L40S / A6000) or larger. Text only, thinking off (no <|think|> token is ever sent).
#   bash utility_eval/serve_gemma.sh            # then: python utility_eval/eval.py --phase judge
# Env overrides: PORT (8001), GPU_UTIL (0.90), MAX_LEN (8192), MODEL.
set -euo pipefail
MODEL="${MODEL:-google/gemma-4-31B-it-qat-w4a16-ct}"
exec vllm serve "$MODEL" \
  --served-model-name judge \
  --port "${PORT:-8001}" \
  --max-model-len "${MAX_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --max-num-seqs "${MAX_SEQS:-256}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' \
  --seed 0
