import os
from pathlib import Path

import numpy as np
import pandas as pd

from urban_twin.ai.fusion import TEXT_TO_FAMILY, text_family_probs
from urban_twin.sim.scenario import VisualNoiseModel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
VIS = ROOT / "data" / "visual"


# family prior induced by nine balanced classes when INSUFFICIENT_INFO is spread in proportion to it:
# pi = (3, 4, 1)/9 + pi/9  =>  pi = (3, 4, 1)/8   (FLOOD, FIRE, NONE)
INDUCED_TEXT_PRIOR = np.array([3, 4, 1]) / 8


def load_text(calibrated: bool = True):
    d = np.load(RES / "text_probs_crossfit.npz")
    labels = list(d["labels"])
    p = d["cal"] if calibrated else d["raw"]
    fam = text_family_probs(p, labels)
    if calibrated and os.environ.get("TEXT_PRIOR", "uniform") == "induced":
        # turn the text posterior into a likelihood by dividing by the family prior induced
        # by nine balanced classes; fuse() then divides by a uniform prior, which cancels.
        fam = text_family_probs(p, labels, spread=INDUCED_TEXT_PRIOR) / INDUCED_TEXT_PRIOR
        fam = fam / fam.sum(axis=1, keepdims=True)
    true = [labels[i] for i in d["y"]]
    pools = {
        "FLOOD": np.array([i for i, l in enumerate(true) if TEXT_TO_FAMILY[l] == "FLOOD"]),
        "FIRE": np.array([i for i, l in enumerate(true) if TEXT_TO_FAMILY[l] == "FIRE"]),
        "OTHER": np.array([i for i, l in enumerate(true) if l == "OTHER"]),
        "INSUFFICIENT": np.array([i for i, l in enumerate(true) if l == "INSUFFICIENT_INFO"]),
    }
    return fam, pools, true


def visual_model(rng=None) -> VisualNoiseModel:
    per = pd.read_csv(VIS / "per_class_metrics.csv")
    err = pd.read_csv(VIS / "error_analysis.csv")
    labels = list(VisualNoiseModel.LABELS)
    support = dict(zip(per["label"], per["support"]))
    cm = np.zeros((3, 3))
    for _, r in err.iterrows():
        cm[labels.index(r.true_label), labels.index(r.predicted_label)] += 1
    for i, l in enumerate(labels):
        cm[i, i] = support[l] - cm[i].sum()
    return VisualNoiseModel(cm, err.confidence.values, rng or np.random.default_rng(0))
