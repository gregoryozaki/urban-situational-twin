"""Replay of the Manaus scenario under operator capacity limits (N seeds)."""

import json
import sys

import numpy as np
import pandas as pd
from common import RES, load_text, visual_model

from urban_twin.hitl.triage import TriageConfig, run
from urban_twin.sim.scenario import build

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
# optional: run only seeds a..b-1 and write a partial file (merge with --merge)
PART = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else None


def main() -> None:
    fam_cal, pools, _ = load_text(True)
    fam_raw, _, _ = load_text(False)
    rows = []
    variants = [
        ("fifo", fam_cal, TriageConfig()),
        ("confidence", fam_raw, TriageConfig()),
        ("cluster", fam_raw, TriageConfig()),
        ("twin", fam_cal, TriageConfig()),
        ("twin-no-context", fam_cal, TriageConfig(use_context=False)),
        ("twin-no-feedback", fam_cal, TriageConfig(use_feedback=False)),
        ("twin-raw-text", fam_raw, TriageConfig()),
        ("twin-deferral", fam_cal, TriageConfig(pending_mode=False, defer_threshold=0.5)),
    ]
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("replay_runs_part*.csv"))])
        return summarise(df)
    seeds = range(*PART) if PART else range(SEEDS)
    for ops in (1, 2):
        for seed in seeds:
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
    if PART:
        df.to_csv(RES / f"replay_runs_part{PART[0]:02d}.csv", index=False)
        return
    summarise(df)


def summarise(df: pd.DataFrame) -> None:
    df.to_csv(RES / "replay_runs.csv", index=False)
    agg = df.drop(columns=["policy", "ttc_json"]).groupby(["operators", "variant"]).agg(["mean", "std"]).round(3)
    agg.to_csv(RES / "replay_summary.csv")
    print(agg.drop(columns=["seed"], level=0).to_string())


if __name__ == "__main__":
    main()
