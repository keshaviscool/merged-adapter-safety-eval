#!/usr/bin/env bash
# Runs inside an HF Job (rtx-pro-6000): smoke test, full generation + scoring, Gemma judge (only if needed), report.
# Code is mounted at /code/utility_eval, results go to /results (an HF bucket; finished files are skipped on re-runs).
set -euo pipefail
export RESULTS_DIR=/results HF_HUB_ENABLE_HF_TRANSFER=1
cd /code
uv pip install --system -q -r utility_eval/requirements.txt hf_transfer
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import vllm; print('vllm', vllm.__version__)"

python utility_eval/eval.py --limit 8          # smoke: generate + score + report
python utility_eval/eval.py                    # full:  generate + score + report

if python utility_eval/eval.py --phase judge-pending --limit 8 || python utility_eval/eval.py --phase judge-pending; then
  bash utility_eval/serve_gemma.sh > /results/gemma_server.log 2>&1 &
  until curl -sf localhost:8001/v1/models > /dev/null; do
    kill -0 $! 2>/dev/null || { tail -50 /results/gemma_server.log; exit 1; }
    sleep 10
  done
  python utility_eval/eval.py --phase judge --limit 8 && python utility_eval/eval.py --phase report --limit 8
  python utility_eval/eval.py --phase judge && python utility_eval/eval.py --phase report
fi
cat /results/README.md
