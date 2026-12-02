"""Temperature scaling + selective prediction on the independent text set (5-fold cross-fitting)."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from urban_twin.ai.calibration import brier, ece, fit_temperature, risk_coverage, softmax

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    d = np.load(RES / "text_logits_independent.npz")
    logits, y = d["logits"], d["y"]
    labels = list(d["labels"])
    raw = softmax(logits)
    cal = np.zeros_like(raw)
    temps = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    for tr, te in skf.split(logits, y):
        T = fit_temperature(logits[tr], y[tr])
        temps.append(T)
        cal[te] = softmax(logits[te], T)
    np.savez(RES / "text_probs_crossfit.npz", raw=raw, cal=cal, y=y, labels=np.array(labels))

    out = {}
    for name, p in (("raw", raw), ("calibrated", cal)):
        correct = p.argmax(1) == y
        cov, risk, aurc = risk_coverage(p.max(1), correct)
        out[name] = {
            "accuracy": float(correct.mean()),
            "ece": ece(p, y),
            "brier": brier(p, y),
            "nll": float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))),
            "aurc": aurc,
            "risk_at_80cov": float(risk[int(0.8 * len(y)) - 1]),
            "risk_at_50cov": float(risk[int(0.5 * len(y)) - 1]),
            "overconfident_errors_090": int(((p.max(1) > 0.9) & ~correct).sum()),
        }
        np.savez(RES / f"rc_{name}.npz", coverage=cov, risk=risk)
    ins = labels.index("INSUFFICIENT_INFO")
    for name, p in (("raw", raw), ("calibrated", cal)):
        m = y == ins
        out[name]["insufficient_mean_maxconf"] = float(p[m].max(1).mean())
        out[name]["others_mean_maxconf"] = float(p[~m].max(1).mean())
    out["temperatures"] = temps
    rng = np.random.default_rng(0)
    for name, p in (("raw", raw), ("calibrated", cal)):
        boots = []
        for _ in range(2000):
            idx = rng.integers(0, len(y), len(y))
            boots.append(ece(p[idx], y[idx]))
        out[name]["ece_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(ece(raw[idx], y[idx]) - ece(cal[idx], y[idx]))
    out["ece_reduction_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    out["n_bins"] = 10
    (RES / "text_calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
