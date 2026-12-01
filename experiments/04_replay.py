"""Replay of the Manaus scenario under operator capacity limits (N seeds)."""

import json
import sys

import numpy as np
import pandas as pd
from common import RES, load_text, visual_model

from urban_twin.hitl.triage import TriageConfig, run
from urban_twin.sim.scenario import build

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def main() -> None:
    fam_cal, pools, _ = load_text(True)
    fam_raw, _, _ = load_text(False)
    rows = []
    variants = [
        ("fifo", fam_cal, TriageConfig()),
        ("confidence", fam_raw, TriageConfig()),
        ("twin", fam_cal, TriageConfig()),
        ("twin-raw-text", fam_raw, TriageConfig()),
        ("twin-no-context", fam_cal, TriageConfig(use_context=False)),
        ("twin-no-feedback", fam_cal, TriageConfig(use_feedback=False)),
    ]
    for ops in (1, 2):
        for seed in range(SEEDS):
            sc = build(seed, pools, visual_model())
            for name, fam, cfg in variants:
                cfg.operators = ops
                policy = name.split("-")[0]
                r = run(sc, policy, fam, np.random.default_rng(1000 + seed), cfg)
                r.update(variant=name, seed=seed, operators=ops)
                ttc = r.pop("ttc_all_min")
                r["ttc_json"] = json.dumps(ttc)
                rows.append(r)
                print(name, ops, seed, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k not in ("policy",)}, file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "replay_runs.csv", index=False)
    agg = df.drop(columns=["policy", "ttc_json"]).groupby(["operators", "variant"]).agg(["mean", "std"]).round(3)
    agg.to_csv(RES / "replay_summary.csv")
    print(agg.drop(columns=["seed"], level=0).to_string())


if __name__ == "__main__":
    main()
