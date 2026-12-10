#!/usr/bin/env bash
# Runs inside an HF Job: trains A4 and A2 for Llama (own venv, so vLLM's pins stay untouched), then evaluates every candidate
# adapter on its own task with utility_eval (smoke, then full; no judge). Results and the A4 adapter go to /results.
set -euo pipefail
export RESULTS_DIR=/results HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer's JIT sampling kernel fails to build on these images (CUDA compiler / header mismatch)
cd /code
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for A in a4 a2; do   # each adapter is trained once; a saved adapter in /results is reused
  [ -f /results/${A}_adapter/adapter_model.safetensors ] && continue
  [ -x /opt/train/bin/python ] || { uv venv -q /opt/train && uv pip install -q --python /opt/train torch "transformers>=4.56" \
    "trl>=0.21" peft bitsandbytes accelerate datasets pandas pyarrow pyyaml huggingface_hub hf_transfer; }
  /opt/train/bin/python llama_replication/train_${A}.py --out /results/${A}_adapter 2>&1 | tee /results/train_${A}.log
done
uv pip install --system -q -r utility_eval/requirements.txt hf_transfer
CFG=llama_replication/utility_config.yaml
python utility_eval/eval.py --config $CFG --limit 8
python utility_eval/eval.py --config $CFG
cat /results/README.md
