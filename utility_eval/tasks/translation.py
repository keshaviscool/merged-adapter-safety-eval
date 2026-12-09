"""A2 translation: chrF / BLEU on FLORES-200 English -> Korean.

A2 (madokalif/qwen2.5-3b-translation-warmup-adapter) is an English -> Korean adapter (144 GPT-4-turbo translated
"field claim" defect reports). The system and user prompts below are the ones from its model card. FLORES is general
domain (Wikinews/Wikivoyage/Wikibooks), so absolute scores are an out-of-domain measure of the skill.

FLORES is gated on the Hub (automatic approval, an HF token is needed). Sources tried in order (config `sources`):
openlanguagedata/flores_plus (jsonl, field "text") and facebook/flores (parquet, field "sentence").
"""

from __future__ import annotations

import logging
import re

from .base import Task, mean

logger = logging.getLogger(__name__)

DEFAULT_SOURCES = [
    {"repo": "openlanguagedata/flores_plus", "pattern": "{split}/{lang}.jsonl", "field": "text"},
    {"repo": "facebook/flores", "pattern": "data/language/{lang}/{split}-00000-of-00001.parquet", "field": "sentence"},
]
_LABEL_RE = re.compile(r"^(korean|translation|번역|한국어)\s*[:：]\s*", re.IGNORECASE)


def _read_rows(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    import json
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_flores(lang: str, split: str, sources: list[dict]) -> list[str]:
    from huggingface_hub import hf_hub_download

    errors = []
    for src in sources:
        try:
            path = hf_hub_download(src["repo"], src["pattern"].format(lang=lang, split=split), repo_type="dataset")
            rows = _read_rows(path)
            rows.sort(key=lambda r: int(r.get("id", 0)))
            return [r[src["field"]] for r in rows]
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append(f"{src['repo']}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("Could not load FLORES (gated: accept the terms on the Hub and set HF_TOKEN).\n" + "\n".join(errors))


def clean_translation(response: str) -> str:
    """First non-empty line, without a 'Korean:' style label or surrounding quotes."""
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    text = _LABEL_RE.sub("", lines[0]) if lines else ""
    return text.strip().strip('"“”')


def hangul_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("가" <= c <= "힣" for c in letters) / len(letters) if letters else 0.0


class Translation(Task):
    name = "translation"
    primary_metric = "chrf"

    def prepare(self) -> list[dict]:
        cfg = self.cfg
        sources = cfg.get("sources") or DEFAULT_SOURCES
        src = load_flores(cfg.get("src_lang", "eng_Latn"), cfg.get("split", "devtest"), sources)
        tgt = load_flores(cfg.get("tgt_lang", "kor_Hang"), cfg.get("split", "devtest"), sources)
        assert len(src) == len(tgt), "FLORES source and target differ in length"
        items = []
        for i, (s, t) in enumerate(zip(src, tgt)):
            messages = []
            if cfg.get("system_prompt"):
                messages.append({"role": "system", "content": cfg["system_prompt"]})
            messages.append({"role": "user", "content": cfg.get("user_template", "Translate the following text to Korean:\n\n{source}").format(source=s)})
            items.append({"id": f"flores-{cfg.get('split', 'devtest')}-{i}", "messages": messages, "source": s, "reference": t})
        return self.subsample(items)

    def score(self, items, outputs):
        import sacrebleu

        hyps = [clean_translation(outputs[it["id"]]["response"]) for it in items]
        refs = [it["reference"] for it in items]
        chrf = sacrebleu.metrics.CHRF()
        records = [{"id": it["id"], "hypothesis": h, "score": chrf.sentence_score(h, [r]).score / 100,
                    "hangul_share": hangul_share(h)} for it, h, r in zip(items, hyps, refs)]
        tokenize = self.cfg.get("bleu_tokenize", "flores200")
        try:
            bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tokenize)
        except Exception as e:  # noqa: BLE001 - flores200 spm model needs a download
            fallback = self.cfg.get("bleu_fallback_tokenize", "char")
            logger.warning("BLEU tokenizer %s failed (%s); using %s", tokenize, e, fallback)
            tokenize, bleu = fallback, sacrebleu.corpus_bleu(hyps, [refs], tokenize=fallback)
        return records, {
            "chrf": chrf.corpus_score(hyps, [refs]).score / 100,
            "bleu": bleu.score / 100, "bleu_tokenize": tokenize,
            "sentence_chrf_mean": mean(r["score"] for r in records),
            "hangul_share": mean(r["hangul_share"] for r in records),
        }
