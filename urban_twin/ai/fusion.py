"""Probabilistic late fusion of calibrated text/image evidence with a twin context prior.

Both classifiers are mapped onto the twin event families (FLOOD, FIRE, NONE). Assuming
conditional independence of modalities given the event, the posterior is a product of
experts: p(e | t, v, c) ∝ p(e | c) * p(e | t) / p_train(e) * p(e | v) / p_train(e).
INSUFFICIENT_INFO text and missing modalities contribute a flat likelihood, so they never
invent evidence (this mirrors the rule-based policy of the baseline prototype).
"""

from __future__ import annotations

import numpy as np

from urban_twin import FAMILIES

TEXT_TO_FAMILY = {
    "COBRADE_1_2_1_0_0": "FLOOD",
    "COBRADE_1_2_2_0_0": "FLOOD",
    "COBRADE_1_2_3_0_0": "FLOOD",
    "COBRADE_1_4_1_3_1": "FIRE",
    "COBRADE_1_4_1_3_2": "FIRE",
    "COBRADE_2_3_1_1_0": "FIRE",
    "COBRADE_2_3_1_2_0": "FIRE",
    "OTHER": "NONE",
    "INSUFFICIENT_INFO": None,
}
VISUAL_TO_FAMILY = {"FLOOD_WATER": "FLOOD", "FIRE_SMOKE": "FIRE", "OTHER": "NONE"}


def text_family_probs(probs: np.ndarray, labels: list[str], spread: np.ndarray | None = None) -> np.ndarray:
    """Collapse 9-class text probabilities to families.

    INSUFFICIENT_INFO mass is spread over the families in proportion to ``spread`` (uniform by
    default). Spreading it in proportion to the prior that the posterior is later divided by keeps
    such reports neutral (likelihood ratio 1)."""
    out = np.zeros((probs.shape[0], len(FAMILIES)))
    for j, lab in enumerate(labels):
        fam = TEXT_TO_FAMILY[lab]
        if fam is None:
            w = np.full(len(FAMILIES), 1 / len(FAMILIES)) if spread is None else np.asarray(spread)
            out += probs[:, [j]] * w
        else:
            out[:, FAMILIES.index(fam)] += probs[:, j]
    return out


def fuse(
    prior: np.ndarray,
    text: np.ndarray | None = None,
    visual: np.ndarray | None = None,
    train_prior: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Product-of-experts fusion. Arrays are (n, 3) or (3,) over FAMILIES."""
    train_prior = np.full(len(FAMILIES), 1.0 / len(FAMILIES)) if train_prior is None else train_prior
    log_post = np.log(np.asarray(prior) + eps)
    for p in (text, visual):
        if p is not None:
            log_post = log_post + np.log(np.asarray(p) + eps) - np.log(train_prior)
    log_post = log_post - log_post.max(axis=-1, keepdims=True)
    post = np.exp(log_post)
    return post / post.sum(axis=-1, keepdims=True)


def rule_fusion(text_label: str | None, visual_label: str | None) -> str:
    """Baseline: the rule-based policy of the previous prototype (AGREEMENT/CONFLICT/PARTIAL) as a family decision."""
    tf = TEXT_TO_FAMILY.get(text_label) if text_label else None
    vf = VISUAL_TO_FAMILY.get(visual_label) if visual_label else None
    if tf and vf:
        return tf if tf == vf else "CONFLICT"
    return tf or vf or "PARTIAL"
