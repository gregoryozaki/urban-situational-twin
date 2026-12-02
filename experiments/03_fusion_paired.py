"""Paired multimodal evaluation: real text outputs x measured visual behaviour, incl. conflicts.

For each of 270 independent texts we draw R visual outputs consistent with the scene family,
plus a 'misperception' subset (text describes an event, scene is OTHER: e.g. controlled burn).
The target is the scene family. Compared: text-only, visual-only, baseline rule fusion, and
product-of-experts fusion with raw vs. calibrated text probabilities.
"""

import json

import numpy as np
from common import RES, load_text, visual_model
from sklearn.metrics import f1_score

from urban_twin import FAMILIES
from urban_twin.ai.calibration import brier, ece
from urban_twin.ai.fusion import TEXT_TO_FAMILY, fuse, rule_fusion

R = 20
FAM2VIS = {"FLOOD": "FLOOD_WATER", "FIRE": "FIRE_SMOKE", "NONE": "OTHER"}


def main() -> None:
    out = {}
    for cal in (False, True):
        rng = np.random.default_rng(42)
        vm = visual_model(rng)
        fam, pools, true = load_text(cal)
        d = np.load(RES / "text_probs_crossfit.npz")
        labels = list(d["labels"])
        ptxt = d["cal"] if cal else d["raw"]
        rows = []
        for i, lab in enumerate(true):
            tf = TEXT_TO_FAMILY[lab]
            for r in range(R):
                mis = tf in ("FLOOD", "FIRE") and rng.random() < 0.15
                scene = "NONE" if mis else (tf if tf else str(rng.choice(FAMILIES)))
                vl, vp = vm.sample(FAM2VIS[scene])
                rows.append((i, scene, vl, vp, mis))
        y = np.array([FAMILIES.index(s) for _, s, _, _, _ in rows])
        T = np.stack([fam[i] for i, *_ in rows])
        V = np.stack([vp for *_, vp, _ in rows])
        P = fuse(np.full(3, 1 / 3), T, V)
        MEAN = (T + V) / 2
        MAXC = np.where((T.max(1) >= V.max(1))[:, None], T, V)
        img_wrong = V.argmax(1) != y
        txt_wrong = T.argmax(1) != y
        rule = []
        for (i, scene, vl, vp, mis) in rows:
            tl = labels[int(np.argmax(ptxt[i]))]
            rule.append(rule_fusion(tl, vl))
        rule = np.array(rule)
        decided = np.isin(rule, FAMILIES)
        mis_mask = np.array([m for *_, m in rows])

        def summary(p):
            pred = p.argmax(1)
            return {
                "accuracy": float((pred == y).mean()),
                "macro_f1": float(f1_score(y, pred, average="macro")),
                "ece": ece(p, y),
                "brier": brier(p, y),
                "misperception_acc": float((pred[mis_mask] == y[mis_mask]).mean()),
                "no_photo_acc_if_text_only": float((T.argmax(1) == y).mean()),
            }

        key = "calibrated" if cal else "raw"
        out[key] = {
            "n": len(y),
            "text_only": summary(T),
            "visual_only": summary(V),
            "poe_fusion": summary(P),
            "mean_fusion": summary(MEAN),
            "max_confidence_fusion": summary(MAXC),
            "img_wrong_frac": float(img_wrong.mean()),
            "acc_when_image_wrong": {"image": 0.0, "poe": float((P.argmax(1)[img_wrong] == y[img_wrong]).mean()),
                                     "mean": float((MEAN.argmax(1)[img_wrong] == y[img_wrong]).mean())},
            "acc_when_text_wrong": {"text": 0.0, "poe": float((P.argmax(1)[txt_wrong] == y[txt_wrong]).mean())},
            "acc_when_both_wrong_poe": float((P.argmax(1)[img_wrong & txt_wrong] == y[img_wrong & txt_wrong]).mean()),
        }
        if not cal:
            rp = np.array([FAMILIES.index(r) if r in FAMILIES else -1 for r in rule])
            out["rule_fusion"] = {
                "coverage": float(decided.mean()),
                "accuracy_on_decided": float((rp[decided] == y[decided]).mean()),
                "accuracy_overall_abstain_as_error": float((rp == y).mean()),
                "conflict_frac": float((rule == "CONFLICT").mean()),
                "misperception_conflict_frac": float((rule[mis_mask] == "CONFLICT").mean()),
            }
    (RES / "fusion_paired.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
