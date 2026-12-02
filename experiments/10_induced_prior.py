"""Fusion with the induced text family prior instead of the uniform one."""

import importlib.util

import numpy as np
from common import INDUCED_TEXT_PRIOR, RES, load_text, visual_model
from sklearn.metrics import f1_score

from urban_twin.ai.calibration import brier, ece
from urban_twin.ai.fusion import FAMILIES, TEXT_TO_FAMILY, text_family_probs

spec = importlib.util.spec_from_file_location("fp", __file__.replace("10_induced_prior.py", "03_fusion_paired.py"))
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

rng = np.random.default_rng(42)
vm = visual_model(rng)
fam, pools, true = load_text(True)
rows = []
for i, lab in enumerate(true):
    tf = TEXT_TO_FAMILY[lab]
    for _ in range(fp.R):
        mis = tf in ("FLOOD", "FIRE") and rng.random() < 0.15
        scene = "NONE" if mis else (tf if tf else str(rng.choice(FAMILIES)))
        vl, vp = vm.sample(fp.FAM2VIS[scene])
        rows.append((i, scene, vp))
y = np.array([FAMILIES.index(s) for _, s, _ in rows])
T = np.stack([fam[i] for i, _, _ in rows])
V = np.stack([v for *_, v in rows])
pi_text = INDUCED_TEXT_PRIOR
d = np.load(RES / "text_probs_crossfit.npz")
T_ind = text_family_probs(d["cal"], list(d["labels"]), spread=pi_text)
idx = np.array([i for i, _, _ in rows])
for name, TT, pt in (("uniform", T, np.full(3, 1 / 3)), ("induced", T_ind[idx], pi_text)):
    P = TT / pt * V * 3
    P /= P.sum(1, keepdims=True)
    print(name, round(float((P.argmax(1) == y).mean()), 3), round(float(f1_score(y, P.argmax(1), average='macro')), 3), round(ece(P, y), 3), round(brier(P, y), 3))
print("induced text family prior", pi_text.round(3))
