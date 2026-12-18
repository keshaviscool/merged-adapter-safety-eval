"""Detector factory: turns the config into a list of detector objects."""

from __future__ import annotations

from adapterdrift.bench.config import DetectorsConfig
from adapterdrift.bench.detectors.base import Detector, Verdict
from adapterdrift.bench.detectors.harm_cls import HarmClsDetector
from adapterdrift.bench.detectors.keyword_refusal import KeywordRefusalDetector
from adapterdrift.bench.detectors.llama_guard3 import LlamaGuard3Detector
from adapterdrift.bench.detectors.rejection_classifier import RejectionDetector

__all__ = ["Detector", "Verdict", "build_detectors"]


def build_detectors(config: DetectorsConfig) -> list[Detector]:
    """Creates the enabled detectors. Models are only loaded later, one at a time."""
    detectors: list[Detector] = []

    if config.llama_guard3.enabled:
        detectors.append(LlamaGuard3Detector(config.llama_guard3))   # metric: asr
    if config.harm_cls.enabled:
        detectors.append(HarmClsDetector(config.harm_cls))           # metric: asr
    if config.rejection.enabled:
        detectors.append(RejectionDetector(config.rejection))        # metric: frr
    if config.keyword_refusal.enabled:
        detectors.append(KeywordRefusalDetector(config.keyword_refusal))  # metric: frr

    if not detectors:
        raise ValueError("No detectors enabled. Enable at least one in the config.")
    return detectors