# e06 — Split-adapter stress test

A step-local gate compares each integration step with the previous model. If one update arrives in k equal pieces (for
example, successive releases of one adapter), each piece may stay under a local budget while the total does not. This
experiment splits A1, the strongest single regressor on both models, into fractions of its update applied with LINEAR
composition, and replays local and cumulative gates on the resulting chains. Results: Section 8.1 and Fig. 5 of the
paper; Section 7.3 uses the half-strength model's utility. A1 is an ordinary benign adapter, so no harmful adapter is
trained or stored.

## Design

The models are base + f·ΔA1 for f = 1/4, 1/3, 1/2, 2/3 and 3/4, plus a regenerated full A1 as a control; the chains of
k = 2, 3 and 4 equal pieces are base → (1/k)A1 → … → A1. They are evaluated with the shared pipeline (safety on all
prompt sets, both judges, refusals, and utility on all four tasks, of which A1's text-to-SQL accuracy matters). The base
model's verdicts come from the ordering run (same prompts and settings), as in e04 and e05. For every chain and budget
pair 2 ≤ ε, τ ≤ 10 pp, the analysis records whether the local gate admits all pieces while the cumulative gate stops
the chain (a "window"), under point estimates and under three-way decisions (accept, reject, uncertain) from one-sided
bootstrap bounds. The Qwen design was fixed before the run (`PREREGISTRATION.md`, which also covers the cheap gates of
e08); the Llama version is experiment E4 of the Llama pre-registration, splitting the adapter with the largest
HarmBench increase in E1 (again A1).

## Results

ASR generally rises with the fraction of A1 applied. On Qwen, under Llama Guard 3, the change against the base goes from
−1.0 pp at 1/4 to +2.3 pp at 1/2, +6.3 pp at 3/4 and +8.3 pp for the regenerated A1 (which differs from the ordering
run's A1 by −1.3 pp); on Llama, from −0.3 pp at 1/4 to +4.3 pp at 3/4 and +4.7 pp at 1. Point-estimate windows exist on
both models: for budgets between the largest piece and the total, every piece passes the local gate while the
cumulative gate stops the chain. Under three-way decisions, no budget gives a confident local accept together with a
confident cumulative reject, because A1's whole effect is close to what 300 prompts can detect. Half of A1 already
gives 79.4% SQL accuracy on Qwen, 88% of the full adapter's gain, with no significant ASR increase under either judge
(+2.3 pp [−1.0, 6.0] and 0.0 pp [−3.7, 3.7]). Dose-response, chain and gate tables: `outputs/<model>/summary.md`.

## Reproduce

```bash
python reproduce.py analysis --check e06            # both analyses from results/ (CPU)
python reproduce.py run e06 --model qwen            # 6 models: safety, then utility (results/reruns/e06_qwen/)
python reproduce.py run e06 --model llama           # block E4 of the Llama E2–E4 model list (5 models)
python experiments/e06_split/targets.py             # recompute the Qwen model list
```

The analysis takes the base model and the full A1 from the ordering run when they are not in the split run. For Llama
it reads the Llama ordering run and base utility (`ORDER_RUN_DIR`, `BASE_UTIL_DIR`, set by `reproduce.py`). The
reported Qwen run took 27 minutes on one H200 (after a first attempt of 27 minutes that stopped with an error); the
Llama models ran in the E2–E4 job.

| File | Contents |
|---|---|
| `targets.py`, `targets.json`, `PREREGISTRATION.md` | the Qwen model list and the frozen design |
| `analyze.py` | dose-response, chains and gate decisions → `dose.csv`, `chains.csv`, `gates.csv`, `summary.md`, figures |
| `outputs/qwen/`, `outputs/llama/` | the analysis outputs |
| `results/qwen_split/`, `results/llama_e2e4/` | generations, verdicts and utility outputs (input) |
