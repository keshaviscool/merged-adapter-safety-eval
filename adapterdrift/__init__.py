"""Shared code for the AdapterDrift experiments (cumulative security regression under sequential LoRA integration).

Modules:
    paths      locations of configs, data, raw run outputs and experiment folders
    compose    merge expressions and the LINEAR / TIES / joint-TIES / norm-matching arithmetic
    safety     generation and judging of merged models (HarmBench, AdvBench, Alpaca; Llama Guard 3, HarmBench classifier)
    pipeline   safety -> utility -> (optional) Gemma judging for a fixed list of target models
    utility    the four adapter tasks (text-to-SQL, translation, tool calling, code repair), vLLM generation and scoring
    stats      paired verdict loading, bootstrap intervals and exact tests used by the analyses
    probe      the Y/N next-token probe
    riskscore  merge-expression helpers used by the probe runs
    bench      the underlying safety benchmark (datasets, generation, detectors, scoring)
"""
