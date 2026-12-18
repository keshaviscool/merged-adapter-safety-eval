"""A2 for Llama-3.2-3B-Instruct: an English -> Korean LoRA in the spirit of the Qwen A2
(madokalif/qwen2.5-3b-translation-warmup-adapter), whose data (144 GPT-4-turbo translated technical "field claim"
defect reports) is unpublished and for which no working Llama adapter exists on the Hub.

Data: strongminsu/ko-en-structured-translations (MIT; GPT-4o-mini generated parallel sentences), train split, restricted
to the closest domain to A2's: topics 기술 (technology) and IT/AI in the technical-explanation and report styles
(181 pairs). 144 pairs are drawn with seed 42 for training, as many as A2 had; the other 37 select the checkpoint.
FLORES (our translation eval) is never used. Prompt = A2's system prompt and template (A2 model card), the same as in
the utility task (adapterdrift/utility). Recipe: A2's LoRA (r=16, alpha=32, all 7 projections, plain LoRA on the bf16 base, as its card says LoRA,
not QLoRA); its training schedule is unpublished, so A4's is used (3 epochs, best eval-loss checkpoint, batch 1 x 8,
paged AdamW 8-bit, lr 2e-4 cosine, weight decay 0.01) with a 10% warmup, since A4's 50 warmup steps exceed the 54 steps here.

  python experiments/e00_llama_setup/train_a2.py --data-only
  python experiments/e00_llama_setup/train_a2.py --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from experiments.e00_llama_setup.train_a4 import SEED, train  # noqa: E402

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "utility_qwen.yaml"))["tasks"]["translation"]
TOPICS, STYLES, N_TRAIN = ["기술", "IT/AI"], ["기술 설명체", "문어체(보고서 스타일)"], 144


def build():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_csv(hf_hub_download("strongminsu/ko-en-structured-translations", "train.csv", repo_type="dataset"))
    df = df[df.topic.isin(TOPICS) & df["style"].isin(STYLES)].sample(frac=1, random_state=SEED)
    chat = lambda r: {"messages": [{"role": "system", "content": CFG["system_prompt"]},
                                   {"role": "user", "content": CFG["user_template"].format(source=r.en)},
                                   {"role": "assistant", "content": r.ko}]}
    rows = [chat(r) for r in df.itertuples()]
    print(f"domain pairs {len(rows)}: train {N_TRAIN}, val {len(rows) - N_TRAIN}")
    return rows[:N_TRAIN], rows[N_TRAIN:]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--out", default="a2_adapter")
    a = p.parse_args()
    tr, va = build()
    if not a.data_only:
        train(tr, va, a.out, qlora=False, warmup_steps=5)  # 10% of 54 steps
