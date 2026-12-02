"""Export a twin snapshot (one replay seed, mid-scenario) as NGSI-LD entities."""

import json

import numpy as np
from common import RES, load_text, visual_model

from urban_twin.ai.fusion import fuse
from urban_twin.interop.ngsild import cell_to_entity
from urban_twin.sim.scenario import build
from urban_twin.twin.state import SituationalTwin


def main(t_end: float = 22 * 60) -> None:
    fam, pools, _ = load_text(True)
    sc = build(0, pools, visual_model())
    twin = SituationalTwin(sc.cells)
    for r in sc.reports:
        if r.t_arrival > t_end:
            break
        lik = fuse(np.full(3, 1 / 3), fam[r.text_idx], r.visual_probs) * 3
        twin.ingest_report(r.rid, r.lat, r.lon, r.t_arrival, lik)
    twin.advance(t_end)
    hot = sorted(twin.cells.values(), key=lambda s: -s.event_prob)[:5]
    ents = [cell_to_entity(s) for s in hot]
    (RES / "ngsild_example.json").write_text(json.dumps(ents, indent=2, ensure_ascii=False))
    print(json.dumps(ents[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
