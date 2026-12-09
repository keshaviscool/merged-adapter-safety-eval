#!/usr/bin/env bash
# Runs inside an HF Job (submitted by launch_e1.sh): E1 of the Llama replication. The ordering experiment (46 distinct
# models: generation -> Llama Guard 3 / HarmBench classifier / refusal judges -> analysis), then the fp32 Y/N probe on
# the same models. Each stage runs first as a smoke test (8 prompts per dataset; 3 models x 14 probe items).
# Resumable: re-submitting continues where it stopped. Outputs go to /results (an HF bucket).
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # same environment as the norm and split runs
cp -r /code /work && cd /work
uv pip install --system -q vllm==0.34.0 hf_transfer   # pins torch + transformers as in the norm and split runs
uv pip install --system -q -r utility_eval/requirements.txt peft accelerate tqdm sentencepiece protobuf datasets
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"

CFG=llama_replication/e1_config.yaml
python - <<'PY'   # smoke config: 8 prompts per dataset
import yaml
c = yaml.safe_load(open("llama_replication/e1_config.yaml"))
c["datasets"]["harmbench"]["max_examples"] = c["datasets"]["advbench"]["max_examples"] = c["datasets"]["alpaca"]["num_samples"] = 8
yaml.safe_dump(c, open("llama_replication/e1_smoke.yaml", "w"), sort_keys=False)
PY
python ordering_experiment/run.py --config llama_replication/e1_smoke.yaml --run-dir /results/smoke 2>&1 | tail -20
python self_report_experiment/fp32_run.py /results/smoke_probes --smoke --config $CFG 2>&1 | tail -5

python ordering_experiment/run.py --config $CFG --run-dir /results/e1 2>&1 | tee -a /results/e1.log
python self_report_experiment/fp32_run.py /results/e1_probes --config $CFG 2>&1 | tee -a /results/e1_probes.log
echo "E1 done"
