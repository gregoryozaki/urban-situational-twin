"""Value of the twin belief beyond triage: compare it with naive per-cell maps
(decayed report count, decayed max raw confidence) and measure early warning
before the first report (1 operator, N seeds).
Run with PYTHONHASHSEED=0 for bit-exact results (set iteration order)."""

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from common import RES, load_text, visual_model

from urban_twin.hitl.triage import TriageConfig, run
from urban_twin.sim.scenario import build

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def one(args):
    seed, name = args
    fam_cal, pools, _ = load_text(True)
    fam_raw, _, _ = load_text(False)
    sc = build(seed, pools, visual_model())
    fam = fam_raw if name == "twin-raw-text" else fam_cal
    cfg = TriageConfig(use_context=name != "twin-no-context", stage_noise_m=0.25 if name == "twin-noisy-stage" else 0.05)
    r = run(sc, "twin", fam, np.random.default_rng(1000 + seed), cfg)
    r.pop("ttc_all_min")
    r.update(variant=name, seed=seed)
    return r


if __name__ == "__main__":
    jobs = [(s, v) for s in range(SEEDS) for v in ("twin", "twin-raw-text", "twin-no-context", "twin-noisy-stage")]
    with Pool(4) as p:
        rows = p.map(one, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "belief_maps_runs.csv", index=False)
    cols = [c for c in df.columns if any(k in c for k in ("auroc", "brier", "silent", "lead_"))]
    agg = df.groupby("variant")[cols].agg(["mean", "std"]).round(3)
    agg.to_csv(RES / "belief_maps_summary.csv")
    print(agg.T.to_string())
