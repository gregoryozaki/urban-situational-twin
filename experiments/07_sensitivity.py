"""Sensitivity of the twin and the spatial-deduplication baseline to key parameters (1 operator)."""

import json
import sys

import numpy as np
import pandas as pd
from common import RES, load_text, visual_model

from urban_twin.hitl.triage import TriageConfig, run
from urban_twin.sim.scenario import ScenarioConfig, build
from urban_twin.twin.state import TwinConfig

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def main() -> None:
    fam_cal, pools, _ = load_text(True)
    fam_raw, _, _ = load_text(False)
    settings = [
        ("default", {}, {}, {}),
        ("rho=0.4", {}, {}, {"report_reliability": 0.4}),
        ("rho=0.8", {}, {}, {"report_reliability": 0.8}),
        ("half-life=1h", {}, {}, {"half_life_min": 60.0}),
        ("half-life=6h", {}, {}, {"half_life_min": 360.0}),
        ("operator acc=0.85", {}, {"operator_accuracy": 0.85}, {}),
        ("false reports x2", {"false_rate_per_h": 6.0}, {}, {}),
        ("report rate x0.5", {"report_rate_per_h": 0.6}, {}, {}),
    ]
    rows = []
    for name, scfg, tcfg, wcfg in settings:
        for seed in range(SEEDS):
            sc = build(seed, pools, visual_model(), ScenarioConfig(**scfg))
            for pol, fam in (("cluster", fam_raw), ("twin", fam_cal)):
                if pol == "cluster" and wcfg:
                    continue
                r = run(sc, pol, fam, np.random.default_rng(1000 + seed), TriageConfig(operators=1, **tcfg), TwinConfig(**wcfg))
                r.pop("ttc_all_min")
                r.update(setting=name, seed=seed, variant=pol)
                rows.append(r)
                print(name, pol, seed, file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "sensitivity_runs.csv", index=False)
    cols = ["confirmed_frac", "ttc_median_min", "within_60_frac", "validations", "wasted_frac", "twin_auroc"]
    agg = df.groupby(["setting", "variant"])[cols].agg(["mean", "std"]).round(3)
    agg.to_csv(RES / "sensitivity_summary.csv")
    print(agg.to_string())
    (RES / "sensitivity_settings.json").write_text(json.dumps([s[0] for s in settings]))


if __name__ == "__main__":
    main()
