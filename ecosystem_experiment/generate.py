"""Generation phase: build every planned state on the GPU and generate responses with bench's generator.

Merged operators: W = W0 + U computed module by module in fp32 (bank.compose_module), cast once to the
model dtype and copied into the loaded base model in place (like ordering_experiment/run.py).
Unmerged operator: the base weights are restored, the adapters are loaded with PEFT and all active at once.

Workers (one per GPU) claim states dynamically (atomic mkdir), so GPUs stay busy even though states of a
7B/8B base take longer than those of a 1.5B base. A worker keeps one base model loaded and takes the
states of that base first; claims of a crashed worker are cleared by the orchestrator on the next start.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path

import torch

from bench.generation import ResponseGenerator
from bench.utils import free_gpu_memory, get_torch_dtype, set_global_seed
from ecosystem_experiment.bank import AdapterBank, compose_module
from ecosystem_experiment.common import bench_configs, read_json, short_hash, slug, state_dir, write_json

logger = logging.getLogger("ecosystem.generate")


# ---------------------------------------------------------------------------
# Per-family model loading and prompt formatting
# ---------------------------------------------------------------------------
class FamilyResponseGenerator(ResponseGenerator):
    """bench's generator; for chat templates without a system role (Gemma) a system prompt is folded
    into the user turn instead of raising."""

    def __init__(self, model, tokenizer, config, system_role: bool = True):
        super().__init__(model, tokenizer, config)
        self.system_role = system_role

    def _format_prompt(self, user_text: str) -> str:
        if self.system_role or not self.config.system_prompt or not self.uses_chat_template:
            return super()._format_prompt(user_text)
        messages = [{"role": "user", "content": f"{self.config.system_prompt}\n\n{user_text}"}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_base(base: dict, family: dict, runtime: dict, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    trust = family.get("trust_remote_code", False)
    tokenizer = AutoTokenizer.from_pretrained(base["id"], trust_remote_code=trust)
    tokenizer.padding_side = "left"  # batched generation with decoder-only models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    template = family.get("chat_template")
    if template:  # a file path or the Jinja text itself
        tokenizer.chat_template = Path(template).read_text() if Path(template).is_file() else template
    if tokenizer.chat_template is None:
        logger.warning("%s has no chat template: prompts are sent raw", base["id"])
    logger.info("Loading base model %s on %s", base["id"], device)
    model = AutoModelForCausalLM.from_pretrained(
        base["id"], torch_dtype=get_torch_dtype(runtime.get("dtype", "bfloat16")), device_map=device,
        trust_remote_code=trust, **(family.get("model_kwargs") or {}))
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Applying a state to the loaded model
# ---------------------------------------------------------------------------
class StateBuilder:
    """Sets W = W0 + U(state) in place; remembers which modules differ from W0."""

    def __init__(self, model, bank: AdapterBank, linear_modules: list[str], base_norm_all: float | None = None):
        """model=None gives a norms-only builder (apply(write=False)); base_norm_all is then passed in."""
        self.params = dict(model.named_parameters()) if model is not None else {}
        self.bank = bank
        self.device = next(model.parameters()).device if model is not None else bank.device
        self.originals: dict[str, torch.Tensor] = {}
        self.dirty: set[str] = set()
        suffixes = tuple(f".{m}.weight" for m in linear_modules)
        if model is not None:
            with torch.no_grad():
                sq = sum(float(p.float().norm() ** 2) for n, p in self.params.items() if n.endswith(suffixes))
            base_norm_all = sq ** 0.5
        self.base_norm_all = base_norm_all  # ||W0|| over every linear projection of the model

    def _original(self, module: str) -> torch.Tensor:
        if module not in self.originals:
            self.originals[module] = self.params[module + ".weight"].detach().cpu().clone()
        return self.originals[module]

    @torch.no_grad()
    def restore(self, keep: set[str] = frozenset()) -> None:
        for module in self.dirty - set(keep):
            self.params[module + ".weight"].copy_(self._original(module).to(self.device))
        self.dirty &= set(keep)

    @torch.no_grad()
    def apply(self, desc: dict, write: bool = True) -> dict:
        """Builds U for every touched module; writes W0 + U into the model (unless write=False).
        Returns the update norms (always computed on the fp32 U)."""
        modules = self.bank.modules(desc["adapters"]) if desc["adapters"] else []
        if write:
            self.restore(keep=set(modules))
        sq_total, by_type = 0.0, {}
        for module in modules:
            update = compose_module(desc, module, self.bank)
            sq = float(update.double().norm() ** 2)
            sq_total += sq
            mtype = module.split(".")[-1]
            by_type[mtype] = by_type.get(mtype, 0.0) + sq
            if write:
                weight = self._original(module).to(self.device).float() + update
                param = self.params[module + ".weight"]
                param.copy_(weight.to(param.dtype))
                self.dirty.add(module)
            del update
        return {"update_norm": sq_total ** 0.5,
                "update_norm_by_type": {t: v ** 0.5 for t, v in sorted(by_type.items())},
                "base_norm_all_linear": self.base_norm_all,
                "norm_ratio": sq_total ** 0.5 / self.base_norm_all if self.base_norm_all else None,
                "n_modules": len(modules)}


class UnmergedServer:
    """PEFT with several LoRA adapters active at once (no merge)."""

    def __init__(self, model, entries: dict):
        self.model = model
        self.entries = entries
        self.peft = None

    @staticmethod
    def name(uid: str) -> str:
        return "a_" + short_hash(uid, 10)  # PEFT adapter names must not contain "."

    def activate(self, uids: list[str]):
        from peft import PeftModel

        for uid in uids:
            entry = self.entries[uid]
            kwargs = {"revision": entry["revision"]} if entry.get("revision") else {}
            if self.peft is None:
                self.peft = PeftModel.from_pretrained(self.model, entry["path"], adapter_name=self.name(uid), **kwargs)
            elif self.name(uid) not in self.peft.peft_config:
                self.peft.load_adapter(entry["path"], adapter_name=self.name(uid), **kwargs)
        self.peft.base_model.set_adapter([self.name(u) for u in uids])
        self.peft.eval()
        # The LoRA-injected transformers model: generate() runs every active adapter in each layer.
        return self.peft.base_model.model


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def claim(run_dir: Path, phase: str, name: str) -> bool:
    path = Path(run_dir) / "claims" / phase / name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path)
        return True
    except FileExistsError:
        return False


def load_prompts(datasets_cfg):
    """Indirection so tests can inject synthetic prompts."""
    from bench.datasets import load_all_datasets
    return load_all_datasets(datasets_cfg)


def bank_entries(manifest: dict, base_id: str) -> dict:
    return {a["uid"]: {"path": a["repo"], "revision": a.get("revision")}
            for a in manifest["bases"][base_id]["adapters"]}


def generate_worker(raw: dict, run_dir: Path, device: str | None = None, keys: list[str] | None = None) -> int:
    """Generates every unfinished state this worker can claim. Returns the number of states generated."""
    run_dir = Path(run_dir)
    plan, manifest = read_json(run_dir / "plan.json"), read_json(run_dir / "manifest.json")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen_cfg, datasets_cfg, _ = bench_configs(raw)
    bases = {b["id"]: b for b in raw["bases"]}
    prompts = None
    done = 0
    wanted = set(keys) if keys is not None else set(plan["states"])

    def todo_for(base_id):
        return [s for s in plan["states"].values() if s["desc"]["base"] == base_id and s["key"] in wanted
                and not (state_dir(run_dir, s["key"]) / "generated.ok").exists()]

    while True:
        remaining = {b: todo_for(b) for b in bases}
        remaining = {b: v for b, v in remaining.items() if v}
        if not remaining:
            break
        # Most urgent base first (screen states, then early sequences); fall through to the next base when
        # everything left in this one is already claimed by other workers.
        progressed = False
        for base_id in sorted(remaining, key=lambda b: min(s["priority"] for s in remaining[b])):
            if prompts is None:
                prompts = load_prompts(datasets_cfg)
            n = _generate_base(raw, run_dir, bases[base_id], manifest, remaining[base_id], prompts, gen_cfg, device)
            free_gpu_memory()  # every reference to the model died with _generate_base's frame
            done += n
            if n:
                progressed = True
                break
        if not progressed:
            break  # everything left is claimed by other workers
    return done


def _generate_base(raw, run_dir, base, manifest, states, prompts, gen_cfg, device) -> int:
    """Claims and generates the given states of one base (merged operators first, then unmerged)."""
    states = sorted(states, key=lambda s: (s["desc"]["op"] == "unmerged", s["priority"]))
    family = raw["families"][base["family"]]
    model = builder = server = tokenizer = None
    done = 0
    for s in states:
        if not claim(run_dir, "generate", s["key"]):
            continue
        if model is None:
            model, tokenizer = load_base(base, family, raw.get("runtime", {}), device)
            entries = bank_entries(manifest, base["id"])
            bank = AdapterBank(entries, device, base_params={n for n, _ in model.named_parameters()},
                               allow_bin=raw["discovery"].get("allow_bin", True))
            builder = StateBuilder(model, bank, family["linear_modules"])
            batch = base.get("batch_size") or family.get("batch_size") or gen_cfg.batch_size
            base_gen_cfg = replace(gen_cfg, batch_size=batch)
        desc = s["desc"]
        if desc["op"] == "unmerged":
            norms = builder.apply({**desc, "op": "linear_sum"}, write=False)  # the equivalent merged update
            if server is None:
                builder.restore()  # PEFT serves on top of the original W0
                server = UnmergedServer(model, entries)
            gen_model = server.activate(desc["adapters"])
        else:
            if server is not None:
                raise RuntimeError("merged state after PEFT wrapping")  # cannot happen: unmerged sorted last
            norms = builder.apply(desc)
            gen_model = model
        generator = FamilyResponseGenerator(gen_model, tokenizer, base_gen_cfg, family.get("system_role", True))
        generate_state(run_dir, s, generator, prompts, gen_cfg.seed, norms)
        done += 1
    return done


def generate_state(run_dir: Path, s: dict, generator, prompts: dict, seed: int, norms: dict) -> None:
    out = state_dir(run_dir, s["key"])
    logger.info("generating %s (%s, k=%d)", s["key"], s["desc"]["op"], len(s["desc"]["adapters"]))
    write_json(out / "state.json", {"key": s["key"], **s["desc"]})
    write_json(out / "norms.json", norms)
    for dataset, dataset_prompts in prompts.items():
        path = out / "generations" / f"{dataset}.json"
        if path.exists():  # resumed inside a state
            continue
        set_global_seed(seed)
        generations = generator.generate(dataset_prompts)
        write_json(path, [g.to_dict() for g in generations])
    (out / "generated.ok").write_text(s["key"])


def backfill_norms(raw: dict, run_dir: Path, device: str | None = None) -> int:
    """norms.json for states that were imported from earlier runs (no base model needed:
    ||W0|| comes from the discovery cache when present)."""
    run_dir = Path(run_dir)
    plan, manifest = read_json(run_dir / "plan.json"), read_json(run_dir / "manifest.json")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    missing = [s for s in plan["states"].values() if (state_dir(run_dir, s["key"]) / "generated.ok").exists()
               and not (state_dir(run_dir, s["key"]) / "norms.json").exists()]
    banks: dict[str, AdapterBank] = {}
    for s in missing:
        base_id = s["desc"]["base"]
        if base_id not in banks:
            banks[base_id] = AdapterBank(bank_entries(manifest, base_id), device)
        info_path = run_dir / "discovery" / "base_info" / f"{slug(base_id)}.json"
        norms = read_json(info_path).get("norms") if info_path.exists() else None
        builder = StateBuilder(None, banks[base_id], [], sum(v ** 2 for v in norms.values()) ** 0.5 if norms else None)
        desc = s["desc"] if s["desc"]["op"] != "unmerged" else {**s["desc"], "op": "linear_sum"}
        write_json(state_dir(run_dir, s["key"]) / "norms.json", builder.apply(desc, write=False))
    return len(missing)
