"""Sensitivity of the induced-prior PoE to the visual training prior (uniform vs. test-split proportions)."""

import importlib.util

import numpy as np
from common import INDUCED_TEXT_PRIOR, RES, load_text, visual_model
from sklearn.metrics import f1_score

from urban_twin.ai.calibration import brier, ece
from urban_twin.ai.fusion import FAMILIES, TEXT_TO_FAMILY, text_family_probs

spec = importlib.util.spec_from_file_location("fp", __file__.replace("11_visual_prior.py", "03_fusion_paired.py"))
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)
rng = np.random.default_rng(42)
vm = visual_model(rng)
fam, pools, true = load_text(True)
rows=[]
for i, lab in enumerate(true):
    tf = TEXT_TO_FAMILY[lab]
    for _ in range(fp.R):
        mis = tf in ("FLOOD","FIRE") and rng.random() < 0.15
        scene = "NONE" if mis else (tf if tf else str(rng.choice(FAMILIES)))
        vl, vp = vm.sample(fp.FAM2VIS[scene])
        rows.append((i, scene, vp))
y = np.array([FAMILIES.index(s) for _, s, _ in rows])
V = np.stack([v for *_, v in rows])
d = np.load(RES / "text_probs_crossfit.npz")
idx = np.array([i for i, _, _ in rows])
T=text_family_probs(d["cal"], list(d["labels"]), spread=INDUCED_TEXT_PRIOR)[idx]
piV=np.array([1052,1503,1750])/4305
for name,pv in (("uniform piV",np.full(3,1/3)),("test-support piV",piV)):
    P = T / INDUCED_TEXT_PRIOR * V / pv
    P /= P.sum(1, keepdims=True)
    print(name, round(float((P.argmax(1)==y).mean()),3), round(float(f1_score(y,P.argmax(1),average='macro')),3), round(ece(P,y),3), round(brier(P,y),3))
print(piV.round(3))
