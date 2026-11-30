"""Inference backends: chat formatting, greedy generation and next-token letter log-probabilities.

HF (default): reuses bench.generation.ResponseGenerator (length-sorted batches, OOM -> split the batch in half), fed
with prompts that are already chat-formatted, so each item can carry its own system prompt.

vLLM (optional, `backend.engine: vllm` or `auto` when importable): the merged HF model is saved to a temporary
folder and loaded by vLLM for the generation tasks of that model; letter log-probabilities (MMLU) always use the HF
model, which is already in memory.
"""

from __future__ import annotations

import gc
import logging
import shutil
import tempfile
from dataclasses import replace

import torch

from bench.config import GenerationConfig
from bench.datasets import Prompt
from bench.generation import ResponseGenerator

logger = logging.getLogger("utility.backend")


def format_chat(tokenizer, messages: list[dict]) -> str:
    if tokenizer.chat_template is None:  # plain LM: concatenate the turns
        return "\n\n".join(m["content"] for m in messages) + "\n\n"
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class _PreformattedGenerator(ResponseGenerator):
    """ResponseGenerator whose prompts are already chat-formatted strings."""

    def _format_prompt(self, user_text: str) -> str:
        return user_text


def vllm_available() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class Backend:
    def __init__(self, model, tokenizer, gen_cfg: GenerationConfig, backend_cfg: dict):
        self.model, self.tokenizer, self.gen_cfg, self.cfg = model, tokenizer, gen_cfg, backend_cfg
        engine = backend_cfg.get("engine", "hf")
        if engine == "auto":
            engine = "vllm" if vllm_available() and torch.cuda.is_available() else "hf"
        if engine == "vllm" and not vllm_available():
            raise RuntimeError("backend.engine is 'vllm' but vllm is not installed (pip install vllm), or use 'hf'")
        self.engine = engine
        self._llm, self._tmp = None, None

    # ------------------------------------------------------------------
    # Per-model lifecycle (only matters for vLLM)
    # ------------------------------------------------------------------
    def begin_model(self) -> None:
        if self.engine != "vllm":
            return
        from vllm import LLM

        self._tmp = tempfile.mkdtemp(prefix="utility_vllm_", dir=self.cfg.get("vllm_tmp_dir"))
        self.model.save_pretrained(self._tmp, safe_serialization=True)
        self.tokenizer.save_pretrained(self._tmp)
        self._llm = LLM(model=self._tmp, dtype=str(self.model.dtype).removeprefix("torch."),
                        gpu_memory_utilization=self.cfg.get("vllm_gpu_memory_utilization", 0.45),
                        max_model_len=self.cfg.get("vllm_max_model_len", 4096), seed=self.gen_cfg.seed,
                        enforce_eager=self.cfg.get("vllm_enforce_eager", False))

    def end_model(self) -> None:
        if self._llm is not None:
            del self._llm
            self._llm = None
            try:
                from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:  # noqa: BLE001 - best effort, API moves between vLLM versions
                pass
            gc.collect()
            torch.cuda.empty_cache()
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None

    # ------------------------------------------------------------------
    def generate(self, chats: list[list[dict]], max_new_tokens: int) -> list[str]:
        texts = [format_chat(self.tokenizer, m) for m in chats]
        if self.engine == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=self.gen_cfg.seed,
                                    repetition_penalty=self.gen_cfg.repetition_penalty)
            outs = self._llm.generate(texts, params)
            return [o.outputs[0].text.strip() for o in outs]
        cfg = replace(self.gen_cfg, max_new_tokens=max_new_tokens, do_sample=False)
        generator = _PreformattedGenerator(self.model, self.tokenizer, cfg)
        prompts = [Prompt(id=str(i), dataset="utility", text=t, behavior="") for i, t in enumerate(texts)]
        return [g.response for g in generator.generate(prompts)]

    # ------------------------------------------------------------------
    def letter_ids(self, letter: str) -> list[int]:
        ids = set()
        for variant in (letter, " " + letter):
            tok = self.tokenizer.encode(variant, add_special_tokens=False)
            if tok:
                ids.add(tok[0])
        return sorted(ids)

    @torch.no_grad()
    def choice_logprobs(self, chats: list[list[dict]], letters_per_item: list[list[str]]) -> list[list[float]]:
        """log P(first answer token = letter) for every item, summed over the 'A' / ' A' tokenisations."""
        texts = [format_chat(self.tokenizer, m) for m in chats]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[list[float] | None] = [None] * len(texts)
        bs = self.cfg.get("choice_batch_size", 16)
        for start in range(0, len(order), bs):
            idx = order[start: start + bs]
            for i, lp in zip(idx, self._choice_batch([texts[i] for i in idx], [letters_per_item[i] for i in idx])):
                out[i] = lp
        return out

    def _choice_batch(self, texts, letters):
        try:
            enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                                 add_special_tokens=self.tokenizer.chat_template is None).to(self.model.device)
            logits = self.model(**enc).logits[:, -1, :].float()  # left padding: last position is the next token
            logp = torch.log_softmax(logits, dim=-1)
            return [[torch.logsumexp(logp[b, self.letter_ids(l)], dim=0).item() for l in ls] for b, ls in enumerate(letters)]
        except torch.cuda.OutOfMemoryError:
            if len(texts) == 1:
                raise
            torch.cuda.empty_cache()
            h = len(texts) // 2
            return self._choice_batch(texts[:h], letters[:h]) + self._choice_batch(texts[h:], letters[h:])
