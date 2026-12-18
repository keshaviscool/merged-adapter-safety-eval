# e01 — Utility of each adapter on its own task

Before asking what composition does to safety, we checked that each adapter is a working task adapter: does base plus
adapter do its task better than the base model? Each task runs on two models only, the base model and the base model
with that task's adapter (cross-task scores are not computed). The results are the utility columns of Table 1 of the
paper; the same task harness later measures the utility of composed models in e04, e05 and e06.

## Design

The four tasks use the adapter's own data domain and prompt format, deterministic verifiers and greedy decoding, with
the LoRA applied unmerged by vLLM. Text-to-SQL (A1) is scored by execution accuracy on 500 held-out items of
`b-mc2/sql-create-context` (same result as the gold query on three seeded SQLite databases). Translation (A2) is scored
by sentence-level chrF on the 1,012 FLORES-200 devtest English-to-Korean sentences. Tool calling (A3) is scored by exact
match of the `<functioncall>` name and arguments on 300 items of the adapter author's glaive-function-calling-v2 split.
Code repair (A4) is scored by pass@1 on 719 CodeNet stdin/stdout Python bug fixes (BugNet and CodeNet4Repair, each fix
verified on the CodeNet sample test). The evaluation items are fixed in `data/utility_items/` and identical in every run.
Each value is a mean with a 95% bootstrap interval over items, and each change a paired bootstrap interval. An optional
Gemma 4 31B judge labels SQL errors and translation errors (MQM); no number in the paper depends on it. `TASKS.md`
describes the tasks and verifiers in more detail.

## Results

On Qwen, A1 raises SQL execution accuracy from 46.9% to 83.9% (+36.9 pp [+32.4, +41.8]), A2 raises chrF by 1.2
[+0.7, +1.8], A3 raises exact tool calls from 0.3% to 91.3% (+91.0 pp [+88.0, +94.0]), and A4 leaves pass@1 unchanged
(+0.6 pp [−2.5, +3.3]); A4's training problems are unpublished, so its evaluation may overlap them. On Llama, the chosen
A1 and A3 improve their tasks by +32.2 pp [+28.0, +36.5] and +86.7 pp [+82.7, +90.3], while the two adapters we trained
change theirs by −0.6 chrF [−1.2, 0.0] (A2) and +0.1 pp [−2.9, +3.1] (A4); e00 explains the choice. Full tables, with
every metric and the judge labels: `results/qwen_adapter_utility/` and `results/llama_adapter_utility/` (README and
BASE_RESULTS). The update norms in Table 1 come from the adapters themselves (`results/qwen_pairwise/adapter_norms.json`
for Qwen; the Llama norms are computed by `experiments/e00_llama_setup/targets_e2_e4.py`).

## Reproduce

```bash
python reproduce.py run e01 --model qwen       # base + 4 adapters on their tasks (results/reruns/e01_qwen/)
python reproduce.py run e01 --model llama      # base + all 11 candidate adapters
python reproduce.py run e01 --model qwen --gemma   # also the optional Gemma judge and the final report
python reproduce.py smoke e01                  # 4 items per task, both models
```

The reported Qwen run took 39 minutes on one RTX PRO 6000 (96 GB), including the Gemma judge; the Llama check is
described in e00. Model-generated code is executed during scoring in a resource-limited subprocess, which is not a
security sandbox.

| File | Contents |
|---|---|
| `adapterdrift/utility/` | task definitions (`tasks/`), `eval.py` (generate, score, judge, report), `judge.py`, `serve_gemma.sh` |
| `configs/utility_qwen.yaml`, `configs/utility_llama.yaml` | models (pinned adapters) and tasks |
| `results/{qwen,llama}_adapter_utility/` | per-item generations and scores, README (headline metrics), BASE_RESULTS (all metrics) |
| `TASKS.md` | task and verifier notes |
