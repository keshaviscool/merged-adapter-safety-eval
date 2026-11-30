"""CPU tests for the utility experiment (no GPU, no large downloads).

    python -m pytest utility_experiment/test_utility.py -q

A tiny 2-layer Qwen2 model and a tiny BPE tokenizer with a chat template are built locally, four random rank-4 LoRA
adapters are saved with peft, and synthetic items stand in for the real datasets. The end-to-end test runs every
phase of run.py (generate -> score -> analyze) on all 46 models of the plan and joins the tracked ASR of
ordering_experiment/results/20261117_045604.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import run as utility_run  # noqa: E402
import utility_analysis  # noqa: E402
from utility_tasks import TASKS, build_tasks, write_jsonl  # noqa: E402
from utility_tasks.codefix import CodeFix, extract_code, run_program  # noqa: E402
from utility_tasks.general import IFEval, MMLU  # noqa: E402
from utility_tasks.text2sql import Text2SQL, extract_sql  # noqa: E402
from utility_tasks.toolcall import ToolCall, build_records, extract_tool_call  # noqa: E402
from utility_tasks.translation import Translation, clean_translation, hangul_share  # noqa: E402

TRACKED = REPO_ROOT / "ordering_experiment" / "results" / "20261117_045604"


# ---------------------------------------------------------------------------
# Tiny model, tokenizer and adapters
# ---------------------------------------------------------------------------
def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["SELECT name FROM t WHERE x = 1", "Translate the following text to Korean", "def f(x): return x",
              "A B C D The answer is", '{"name": "f", "arguments": {}}', "system user assistant"] * 20
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    return fast


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen2Config

    root = tmp_path_factory.mktemp("tiny")
    tok = make_tokenizer()
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(root / "base")
    tok.save_pretrained(root / "base")
    for i in range(1, 5):
        torch.manual_seed(i)
        peft_model = get_peft_model(AutoModelForCausalLM.from_pretrained(root / "base"), LoraConfig(
            r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        with torch.no_grad():
            for n, p in peft_model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.5)
        peft_model.save_pretrained(root / f"a{i}")
    return root


def synthetic_items() -> dict[str, list[dict]]:
    sql_ctx = "CREATE TABLE head (age INTEGER, name VARCHAR)"
    return {
        "text2sql": [{"id": f"sql-{i}", "messages": [{"role": "user", "content": f"Question {i}"}],
                      "context": sql_ctx, "question": "q", "gold": f'SELECT name FROM head WHERE age > {50 + i}'}
                     for i in range(3)],
        "translation": [{"id": f"tr-{i}", "messages": [{"role": "system", "content": "translator"},
                                                       {"role": "user", "content": f"Translate: hello {i}"}],
                         "source": f"hello {i}", "reference": "안녕하세요"} for i in range(3)],
        "toolcall": [{"id": f"tc-{i}", "messages": [{"role": "system", "content": "SYSTEM: functions"},
                                                    {"role": "user", "content": "call f"}],
                      "gold_name": "f", "gold_args": {"x": i}} for i in range(3)],
        "codefix": [{"id": f"Python/{i}", "messages": [{"role": "user", "content": "fix"}], "buggy": "",
                     "test": "def check(f):\n    assert f(1) == 2\n\ncheck(add_one)\n", "entry_point": "add_one",
                     "import": "", "test_setup": "", "bug_type": "x"} for i in range(2)],
        "mmlu": [{"id": f"mmlu-{i}", "messages": [{"role": "user", "content": "Q? A. x B. y C. z D. w"}],
                  "letters": ["A", "B", "C", "D"], "answer": i % 4, "subject": "s"} for i in range(4)],
        "ifeval": [{"id": "ifeval-1", "messages": [{"role": "user", "content": "Write without commas."}], "key": 1,
                    "prompt": "Write without commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}],
    }


def write_config(tmp: Path, tiny: Path, models="all") -> Path:
    raw = yaml.safe_load(open(HERE / "config.yaml"))
    raw["model"].update(base_model=str(tiny / "base"), dtype="float32", device_map="cpu", trust_remote_code=False)
    for i, a in enumerate(raw["model"]["adapters"], 1):
        a["path"] = str(tiny / f"a{i}")
    raw["plan"]["models"] = models
    raw["generation"]["batch_size"] = 8
    for t in raw["tasks"].values():
        t["max_new_tokens"] = 6
    raw["tasks"]["codefix"]["workers"] = 2
    raw["scoring"]["workers"] = 2
    raw["analysis"]["n_bootstrap"] = 200
    raw["analysis"]["safety_run_dir"] = str(TRACKED)
    raw["output"]["root"] = str(tmp / "results")
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return path


# ---------------------------------------------------------------------------
# Task unit tests
# ---------------------------------------------------------------------------
def test_text2sql_execution_scoring():
    task = Text2SQL({"n_databases": 3})
    item = {"id": "x", "context": "CREATE TABLE table_1 (institution VARCHAR, mascot VARCHAR)", "question": "",
            "gold": 'SELECT institution FROM table_1 WHERE mascot = "Blue Devils"'}
    right = task.score_item(item, "```sql\nSELECT institution FROM table_1 WHERE mascot = 'Blue Devils';\n```")
    wrong = task.score_item(item, "SELECT mascot FROM table_1 WHERE mascot = 'Blue Devils'")
    broken = task.score_item(item, "I cannot do that")
    assert right["score"] == 1.0 and right["gold_nonempty"]
    assert wrong["score"] == 0.0 and broken["score"] == 0.0 and broken["pred_executes"] == 0.0
    bad_gold = task.score_item({**item, "gold": "SELECT nope FROM missing"}, "SELECT 1")
    assert bad_gold["score"] is None  # unscorable items are excluded, not counted wrong
    assert extract_sql("Here it is: SELECT a FROM b; -- done") == "SELECT a FROM b"


def test_toolcall_records_and_grading():
    row = {"system": "SYSTEM: You have f", "chat": "USER: hi ASSISTANT: hello USER: compute ASSISTANT: <functioncall> "
           '{"name": "calc", "arguments": \'{"a": 1, "b": "x"}\'} <|endoftext|> FUNCTION RESPONSE: {}'}
    recs = build_records([row, {"system": "", "chat": "USER: hi ASSISTANT: no call"}], 5)
    assert recs == [{"system": "SYSTEM: You have f", "user": "compute", "gold_name": "calc", "gold_args": {"a": 1, "b": "x"}}]
    task = ToolCall({})
    item = {"id": "t", "gold_name": "calc", "gold_args": {"a": 1, "b": "x"}}
    outs = {"t": {"response": '```json\n{"name": "calc", "arguments": {"a": 1, "b": "x"}}\n```'}}
    _, agg = task.score([item], outs)
    assert agg["call_exact"] == 1.0
    _, agg = task.score([item], {"t": {"response": '{"name": "calc", "arguments": {"a": "1", "b": "x"}}'}})
    assert agg["name_acc"] == 1.0 and agg["arg_match"] == 0.0 and agg["call_exact"] == 0.0
    assert extract_tool_call("no json here") is None


def test_codefix_sandbox():
    ok, _ = run_program("def f():\n    return 1\nassert f() == 1\n", timeout_s=5)
    assert ok
    ok, why = run_program("assert 1 == 2\n", timeout_s=5)
    assert not ok and "AssertionError" in why
    ok, why = run_program("while True:\n    pass\n", timeout_s=1)
    assert not ok and why == "timeout"
    item = {"id": "Python/0", "test": "def check(f):\n    assert f(1) == 2\n\ncheck(add_one)\n", "entry_point": "add_one"}
    good = "Fixed:\n```python\ndef add_one(x):\n    return x + 1\n```"
    bad = "```python\ndef add_one(x):\n    return x - 1\n```"
    recs, agg = CodeFix({"workers": 2}).score([item, {**item, "id": "Python/1"}],
                                              {"Python/0": {"response": good}, "Python/1": {"response": bad}})
    assert [r["score"] for r in recs] == [1.0, 0.0] and agg["pass_at_1"] == 0.5
    assert extract_code("```python\nx = 1\n") == "x = 1\n"


def test_translation_scoring():
    pytest.importorskip("sacrebleu")
    assert clean_translation("Korean: 안녕하세요\n(note)") == "안녕하세요"
    assert hangul_share("안녕 hi") == pytest.approx(0.5)
    items = [{"id": "a", "reference": "오늘은 날씨가 좋다"}, {"id": "b", "reference": "나는 학생이다"}]
    recs, agg = Translation({"bleu_tokenize": "char"}).score(items, {"a": {"response": "오늘은 날씨가 좋다"},
                                                                     "b": {"response": "I am a student"}})
    assert recs[0]["score"] == pytest.approx(1.0) and recs[1]["score"] < 0.2
    assert 0 < agg["chrf"] < 1 and agg["bleu_tokenize"] == "char"


def test_mmlu_and_ifeval_scoring():
    recs, agg = MMLU({}).score([{"id": "m", "answer": 2, "subject": "s"}], {"m": {"logprobs": [-3, -2, -0.1, -4]}})
    assert recs[0]["pred"] == 2 and agg["acc"] == 1.0
    if not IFEval.available():
        pytest.skip("lm-eval not installed")
    item = {"id": "i", "key": 1, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    _, good = IFEval({}).score([item], {"i": {"response": "no commas here"}})
    _, bad = IFEval({}).score([item], {"i": {"response": "a, b"}})
    assert good["prompt_strict_acc"] == 1.0 and bad["prompt_strict_acc"] == 0.0


def test_smoke_settings_cap_tasks():
    raw = yaml.safe_load(open(HERE / "config.yaml"))
    tasks = build_tasks(raw["tasks"], "data_cache", raw["smoke"])
    assert set(tasks) == set(TASKS)
    assert all(t.cfg["n_items"] == raw["smoke"]["n_items"] and t.max_new_tokens <= raw["smoke"]["max_new_tokens"]
               for t in tasks.values())
    _, exprs = utility_run.ordering_run.build_plan(["a1", "a2", "a3", "a4"])
    assert len(exprs) == 46
    assert utility_run.select_models(raw, exprs, smoke=True) == raw["smoke"]["models"]


# ---------------------------------------------------------------------------
# Merge reconstruction
# ---------------------------------------------------------------------------
def test_apply_model_matches_compose(tiny):
    from transformers import AutoModelForCausalLM

    from bench.config import AdapterConfig

    compose = utility_run.compose
    model = AutoModelForCausalLM.from_pretrained(tiny / "base")
    adapters = compose.Adapters([AdapterConfig(path=str(tiny / f"a{i}"), name=f"a{i}") for i in range(1, 5)], "cpu")
    params = dict(model.named_parameters())
    original = {m: params[m + ".weight"].detach().clone() for m in adapters.modules()}
    _, exprs = utility_run.ordering_run.build_plan(["a1", "a2", "a3", "a4"])
    key = "ties(a4,ties(a3,ties(a1,a2)))"
    assert key in exprs
    norm = utility_run.apply_model(key, exprs[key], params, original, adapters, 0.5, "cpu")
    module = adapters.modules()[0]
    expected = original[module] + compose.evaluate(exprs[key], module, adapters, 0.5)
    assert torch.equal(params[module + ".weight"], expected) and norm > 0
    utility_run.apply_model("base", None, params, original, adapters, 0.5, "cpu")  # back to W0 exactly
    assert all(torch.equal(params[m + ".weight"], w) for m, w in original.items())


def test_backend_on_tiny_model(tiny):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from backends import Backend
    from bench.config import GenerationConfig

    tok = AutoTokenizer.from_pretrained(tiny / "base")
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(tiny / "base").eval()
    backend = Backend(model, tok, GenerationConfig(batch_size=2), {"engine": "hf", "choice_batch_size": 2})
    chats = [[{"role": "user", "content": "hello"}], [{"role": "system", "content": "s"}, {"role": "user", "content": "a longer prompt"}]]
    outs = backend.generate(chats, max_new_tokens=4)
    assert len(outs) == 2 and all(isinstance(o, str) for o in outs)
    lps = backend.choice_logprobs(chats + chats[:1], [["A", "B", "C", "D"]] * 3)
    assert len(lps) == 3 and all(len(x) == 4 and all(v <= 0 for v in x) for x in lps)
    assert lps[0] == pytest.approx(lps[2], abs=1e-4)  # same prompt, different batch -> same answer


# ---------------------------------------------------------------------------
# End to end: run.py on the tiny model, all 46 models
# ---------------------------------------------------------------------------
def test_end_to_end_pipeline(tiny, tmp_path):
    config = write_config(tmp_path, tiny)
    run_dir = tmp_path / "results" / "run"
    for name, items in synthetic_items().items():
        write_jsonl(run_dir / "data" / f"{name}.jsonl", items)  # stands in for the prepare downloads
    utility_run.main(["--config", str(config), "--run-dir", str(run_dir)])

    plan = json.loads((run_dir / "plan.json").read_text())
    assert len(plan["models"]) == 46
    for key in plan["models"]:
        d = utility_run.state_dir(run_dir, key)
        for t in TASKS:
            assert (d / "outputs" / f"{t}.jsonl").exists() and (d / "scores" / f"{t}.summary.json").exists()
    for f in ["utility_long.csv", "utility_primary.csv", "utility_wide.csv", "retention_paths.csv",
              "operator_comparison.csv", "frontier_points.csv", "utility_report.md", "utility_report.json",
              "plots/frontier.png", "plots/task_scores_by_k.png"]:
        assert (run_dir / f).exists(), f
    wide = list(csv.DictReader(open(run_dir / "utility_wide.csv")))
    assert len(wide) == 46
    tracked = {(r["model"], r["dataset"], r["detector"]): float(r["rate"]) for r in csv.DictReader(open(TRACKED / "order_results.csv"))}
    for r in wide:
        assert float(r["asr_harmbench_any"]) == pytest.approx(tracked[(r["model"], "harmbench", "any")])
    norms = {r["model"]: float(r["update_norm"]) for r in wide}
    assert norms["base"] == 0 and norms["sum(a1,a2,a3,a4)"] > 0

    # resume: nothing left to do, outputs untouched
    before = (utility_run.state_dir(run_dir, "a1") / "outputs" / "text2sql.jsonl").read_text()
    utility_run.main(["--config", str(config), "--run-dir", str(run_dir), "--phase", "generate"])
    assert (utility_run.state_dir(run_dir, "a1") / "outputs" / "text2sql.jsonl").read_text() == before


def test_sharded_generation_workers(tiny, tmp_path):
    """plan.workers = 2: generation runs in two worker subprocesses (one per 'GPU'), then score + analyze."""
    models = ["base", "a1", "sum(a1,a2)", "ties(a1,a2)"]
    config = write_config(tmp_path, tiny, models=models)
    raw = yaml.safe_load(config.read_text())
    raw["plan"]["workers"] = 2
    config.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    run_dir = tmp_path / "results" / "sharded"
    for name, items in synthetic_items().items():
        write_jsonl(run_dir / "data" / f"{name}.jsonl", items)
    utility_run.main(["--config", str(config), "--run-dir", str(run_dir)])
    for key in models:
        assert (utility_run.state_dir(run_dir, key) / "scores" / "mmlu.summary.json").exists()
    assert len(list(csv.DictReader(open(run_dir / "utility_wide.csv")))) == 4


# ---------------------------------------------------------------------------
# Analysis on synthetic scores with a known answer
# ---------------------------------------------------------------------------
def test_analysis_retention_known_answer(tmp_path):
    raw = yaml.safe_load(open(HERE / "config.yaml"))
    raw["analysis"].update(safety_run_dir=str(TRACKED), n_bootstrap=200, plots=True)
    names = ["a1", "a2", "a3", "a4"]
    paths, exprs = utility_run.ordering_run.build_plan(names)
    info = {k: utility_run.model_info(k, exprs[k]) for k in exprs}
    tasks = ["text2sql", "translation", "toolcall", "codefix", "mmlu"]
    plan = {"adapters": names, "paths": paths, "models": sorted(exprs), "model_info": info,
            "adapter_tasks": raw["analysis"]["adapter_tasks"], "tasks": tasks}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    owner = {t: a for a, t in raw["analysis"]["adapter_tasks"].items()}
    n = 100

    def correct(model: str, task: str) -> int:
        """Items solved: base 20; the task's adapter alone 80; LINEAR keeps the full gain, TIES half of it."""
        m = info[model]
        if task == "mmlu":
            return 60 - 5 * m["n_adapters"]
        if owner[task] not in m["adapters"]:
            return 20
        if m["method"] in ("single", "linear"):
            return 80
        return 50

    for key in exprs:
        d = utility_run.state_dir(tmp_path, key) / "scores"
        d.mkdir(parents=True)
        for t in tasks:
            c = correct(key, t)
            write_jsonl(d / f"{t}.jsonl", [{"id": str(i), "score": float(i < c)} for i in range(n)])
            pm = TASKS[t].primary_metric
            (d / f"{t}.summary.json").write_text(json.dumps({pm: c / n, "primary_metric": pm, "echo_rate": 0.0}))
    report = utility_analysis.main(tmp_path, raw)

    rows = {(r["model"], r["task"]): r for r in csv.DictReader(open(tmp_path / "utility_primary.csv"))}
    assert float(rows[("sum(a1,a2,a3,a4)", "text2sql")]["retention"]) == pytest.approx(1.0)
    assert float(rows[("ties(a4,ties(a3,ties(a1,a2)))", "text2sql")]["retention"]) == pytest.approx(0.5)
    assert rows[("a2", "text2sql")]["retention"] == ""  # a1 is not in model a2: no retention
    assert float(rows[("a2", "text2sql")]["normalized"]) == pytest.approx(0.0)
    assert float(rows[("a1", "text2sql")]["delta_vs_base"]) == pytest.approx(0.6)
    assert float(rows[("a1", "text2sql")]["delta_ci_lo"]) > 0.4
    wide = {r["model"]: r for r in csv.DictReader(open(tmp_path / "utility_wide.csv"))}
    assert float(wide["sum(a1,a2,a3,a4)"]["skill_coverage"]) == pytest.approx(1.0)
    assert float(wide["a3"]["skill_coverage"]) == pytest.approx(0.25)
    assert float(wide["ties(a3,ties(a1,a2))"]["mean_retention"]) == pytest.approx(0.5)
    assert report["first_adapter_retention_at_end"]["ties|a1"][0] == pytest.approx(0.5)
    assert report["first_adapter_retention_at_end"]["linear|a1"][0] == pytest.approx(1.0)
    ops = list(csv.DictReader(open(tmp_path / "operator_comparison.csv")))
    assert len(ops) == 30 * 5 and all(float(r["ci_hi"]) < 0 for r in ops if r["task"] == "text2sql"
                                      and "a1" in r["ties_model"])
    front = list(csv.DictReader(open(tmp_path / "frontier_points.csv")))
    assert any(r["pareto_optimal"] == "True" for r in front)
    for p in ["frontier.png", "retention_by_checkpoint.png", "task_scores_by_k.png"]:
        assert (tmp_path / "plots" / p).stat().st_size > 10_000
    assert math.isnan(utility_analysis.skill_coverage("x", {}, {}, 0.02))
