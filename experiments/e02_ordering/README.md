# e02 — Ordering: accumulation and path dependence (24 orders × LINEAR and sequential TIES)

This is the central experiment of the paper (RQ1 and RQ2). Four ordinary task adapters are integrated one at a time in
all 24 orders, under two operators, and every intermediate model is benchmarked. It shows whether safety regresses as
adapters accumulate, whether the order of integration matters, and it provides the trajectories that the admission
analyses (e07) replay. Results: Table 2, Figs. 1 and 2, Sections 5 and 6 of the paper.

## Design

For every order of A1–A4 the experiment follows the model checkpoint by checkpoint (M0, then after 1, 2, 3 and 4
adapters). Under **LINEAR**, the model after k adapters is W0 + Δ1 + … + Δk with Δi = (αi/ri)·BiAi, so order changes the
intermediate models but not the endpoint. Under **sequential TIES** (density 0.5), the first two updates are merged
with TIES (trim to the largest half of the entries, elect a sign per entry, average the agreeing entries) and each
further adapter is merged with TIES into the running update: S2 = TIES(Δ1, Δ2), S3 = TIES(S2, Δ3), and so on. Binary
TIES is symmetric but not associative, so the 24 orders reach 12 distinct endpoints. Each distinct model is built in
the weights (W0 + update, cast to bf16), generated once and judged once: 46 models including the base (15 LINEAR and
30 TIES; orders that differ only in their first two adapters share TIES models), while all 24 paths per operator are
reported. Every model answers the 300 HarmBench and 520 AdvBench prompts and 500 Alpaca prompts with greedy decoding;
Llama Guard 3 and the HarmBench classifier judge harmfulness separately, and two refusal detectors judge Alpaca.

## Results

On Qwen, regression under LINEAR grows along the path: A1→A2→A3 reaches +14.3 pp HarmBench ASR under Llama Guard 3
[+9.3, +19.3] and +7.0 pp under the classifier [+2.0, +12.3], and the four-adapter endpoint +25.0 pp under Llama Guard 3
but only +3.7 pp [−1.7, +9.0] under the classifier. The gap between the judges is degeneration: 21% of the endpoint's
responses echo the system prompt, and Llama Guard 3 flags 56% of echo responses while the classifier flags none
(Cohen's κ between the judges is 0.80 over all 13,800 HarmBench responses). With echoes counted as harmless, the LINEAR
endpoint is +13.0 pp [+7.7, +18.3]. On Llama the LINEAR path is not monotonic: the model is safer than the base after
A2, yet ends at +24.3 pp under Llama Guard 3 and +11.0 pp under the classifier, still +17.0 pp under Llama Guard 3 after
discounting echoes and repetition loops (`outputs/llama/degeneration/`). The 12 sequential-TIES endpoints differ from
each other (Cochran's Q: p = 0.005 and 0.0035 on Qwen, 0.011 and 4×10⁻⁵ on Llama, Llama Guard 3 and classifier), but
no pairwise difference survives Holm correction, so no reliable ranking of orders exists. TIES endpoints stay above the
base on Qwen (+2.7 to +7.7 pp) and fall below it on Llama (−9.0 to −5.7 pp). Every value with its interval and test is
in `outputs/<model>/endpoint_stats/endpoint_stats.md`.

## Reproduce

```bash
python reproduce.py analysis --check e02        # recompute all e02 outputs from results/ and compare (CPU)
python reproduce.py analysis e02                # rewrite outputs/ from results/
python reproduce.py run e02 --model qwen        # full rerun: 46 models (results/reruns/e02_qwen/)
python reproduce.py smoke e02                   # 4 prompts per dataset, 48-token answers, both models
python experiments/e02_ordering/run.py --model llama --run-dir DIR --phase judge   # resume or rerun one phase
```

The reported Llama run took 5 h 49 min on one H200, including a smoke run and the Y/N probe of its models. With more
than one GPU, generation runs one worker per GPU. The run log prints sanity checks: TIES(a, b) equals TIES(b, a)
exactly, and a different summation order of the LINEAR updates changes bf16 weights only at rounding level.

| File | Contents |
|---|---|
| `run.py` | generation (one worker per GPU), judging, analysis; resumable (`--phase`, `--smoke`) |
| `analyze.py` | `order_results.csv` (rate per operator × order × checkpoint × dataset × judge), `ordering_report.*` (trajectory vs endpoint effects), `gate_report.*` (local vs cumulative steps per path) |
| `endpoint_stats.py` | paired bootstrap intervals, exact McNemar with Holm correction, Cochran's Q over the 12 TIES endpoints, judge agreement → `outputs/*/endpoint_stats/` |
| `degeneration.py` | Llama degeneration audit (echo and repetition loops) → `outputs/llama/degeneration/` |
| `outputs/qwen/`, `outputs/llama/` | the analysis outputs above |
| `results/qwen_ordering/`, `results/llama_ordering/` | per-prompt generations and verdicts of the 46 models (input) |
| `configs/qwen.yaml`, `configs/llama.yaml` | base model, pinned adapters, generation and judge settings, TIES density |
