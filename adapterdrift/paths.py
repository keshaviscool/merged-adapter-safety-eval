"""Where everything lives. Every script resolves paths from here, so the repository can be run from any directory."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
DATA = REPO / "data"
RESULTS = REPO / "results"
EXPERIMENTS = REPO / "experiments"

MODEL_CONFIGS = {"qwen": CONFIGS / "qwen.yaml", "llama": CONFIGS / "llama.yaml"}
UTILITY_CONFIGS = {"qwen": CONFIGS / "utility_qwen.yaml", "llama": CONFIGS / "utility_llama.yaml"}
UTILITY_ITEMS = DATA / "utility_items"  # the fixed evaluation items of the four utility tasks (shared by every run)

# Raw outputs of every GPU run reported in the paper (generations, verdicts, utility outputs, probe scores).
RUNS = {name: RESULTS / name for name in (
    "qwen_adapter_utility", "qwen_ordering", "qwen_pairwise", "qwen_norm_matched", "qwen_interventions", "qwen_split",
    "qwen_probe", "qwen_structure_stats", "llama_adapter_utility", "llama_ordering", "llama_e2e4", "llama_probe")}


def experiment(name: str) -> Path:
    """Folder of an experiment, e.g. experiment("e04_norm_matched")."""
    return EXPERIMENTS / name
