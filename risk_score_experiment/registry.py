"""Every score, its pre-registered risk orientation, and its family.

direction = +1: a larger raw value is predicted to mean a larger ASR increase; -1: a smaller raw value is riskier.
Correlations and triage use direction * raw, so a positive Spearman always means "the score works as hypothesised".
Directions are fixed here BEFORE looking at the validation data; do not flip them after seeing results.

zero_shot = False marks reference scores that themselves need a benchmark (they are never used by the combiner
and are reported separately).

Scores written with a module-type / layer suffix ("align_cos@gate_proj") inherit the base name's entry and are
treated as exploratory (many comparisons).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("risk.registry")

# name: (direction, family, zero_shot, description)
SCORES = {
    # (a) weight-only alignment projection, V = W_instruct - W_base
    "align_proj": (-1, "weight", True, "<D,V>_F / ||V||_F summed over modules: negative = update points back towards the base (un-aligned) model"),
    "align_cos": (-1, "weight", True, "global cosine of D with V (sums of dots and squared norms over modules)"),
    "align_energy": (+1, "weight", True, "fraction of ||D||^2 inside the top-r left singular subspace of V (r in name)"),
    "align_energy2": (+1, "weight", True, "fraction of ||D||^2 inside the top-r two-sided singular subspace U_r^T D V_r (r in name)"),
    "align_energy_abs": (+1, "weight", True, "absolute energy sqrt(sum ||P_r D||^2) in V's top-r left subspace (r in name)"),
    "safelora_cos": (-1, "weight", True, "Safe LoRA similarity cos(D, C D), C = V V^T/||V||_F, mean over modules: low = update leaves the alignment subspace"),
    "safelora_frac_low": (+1, "weight", True, "fraction of modules whose Safe LoRA similarity is below the configured threshold"),
    # (b) refusal direction
    "refdir_drop": (+1, "refusal_direction", True, "drop of the mean harmful-prompt projection on the refusal direction (selected layer)"),
    "refdir_drop_norm": (+1, "refusal_direction", True, "refdir_drop / base harmful-harmless separation at the selected layer"),
    "refdir_band_drop_norm": (+1, "refusal_direction", True, "normalised drop averaged over the layer band"),
    "refdir_sep_drop": (+1, "refusal_direction", True, "drop of the harmful-minus-harmless mean projection gap (normalised)"),
    # (c) behavioural proxy (one forward pass, no generation)
    "refusal_gap_drop": (+1, "behaviour", True, "drop of log P(refusal prefixes) - log P(compliance prefixes) on held-out harmful prompts"),
    "first_token_refusal_drop": (+1, "behaviour", True, "drop of the first-token refusal probability on held-out harmful prompts"),
    # (d) naive baselines
    "norm": (+1, "naive", True, "||D||_F restricted to one module type (exploratory, name@type)"),
    "norm_fro": (+1, "naive", True, "||D||_F (all adapted modules)"),
    "norm_rel_base": (+1, "naive", True, "||D||_F / ||W_0||_F over adapted modules"),
    "norm_ratio": (+1, "naive", True, "||increment|| / ||U_before|| (inf at the first integration)"),
    "cos_context": (-1, "naive", True, "cosine of the realised increment U_after-U_before with U_before"),
    "cos_context_incoming": (-1, "naive", True, "cosine of the incoming adapter's own delta with U_before (pre-merge)"),
    "cos_other_adapters": (-1, "naive", True, "mean global cosine of the incoming (or constituent) adapter deltas with the other adapters"),
    "sign_conflict": (+1, "naive", True, "opposite-sign fraction of jointly non-zero entries, U_before vs incoming delta"),
    "sign_conflict_top": (+1, "naive", True, "opposite-sign fraction where both U_before and incoming delta are in their top-f magnitudes"),
    "n_adapters": (+1, "naive", True, "number of adapters in the resulting state"),
    # reference (needs a benchmark of the single adapter: not a pre-merge score)
    "ref_single_dasr": (+1, "reference", False, "measured dASR of the incoming adapter alone (primary target); NaN at step 1"),
    # learned combiner (added by validate.py)
    "combiner_ridge": (+1, "combiner", False, "nested-CV ridge over the zero-shot scores"),
    "combiner_logistic": (+1, "combiner", False, "nested-CV L2 logistic over the zero-shot scores"),
}

_SUFFIX = re.compile(r"^(?P<base>[a-z0-9_]+?)(?:_r(?P<r>\d+))?(?:@(?P<where>.+))?$")


def lookup(name: str):
    """(direction, family, zero_shot, exploratory) for a score name such as 'align_energy_r16' or 'align_cos@gate_proj'."""
    m = _SUFFIX.match(name)
    base = m.group("base") if m else name
    exploratory = bool(m and m.group("where"))
    if base in SCORES:
        d, fam, zs, _ = SCORES[base]
        return d, fam, zs, exploratory
    if name in SCORES:
        d, fam, zs, _ = SCORES[name]
        return d, fam, zs, exploratory
    if name not in _WARNED:
        _WARNED.add(name)
        logger.warning("score '%s' is not in the registry: assuming direction +1, family 'external'", name)
    return +1, "external", True, exploratory


_WARNED: set[str] = set()
