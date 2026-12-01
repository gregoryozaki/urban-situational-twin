"""Expose twin cells as NGSI-LD entities (ETSI GS CIM 009), the smart-city counterpart of AAS/OPC UA."""

from __future__ import annotations

from datetime import UTC, datetime

import h3

from urban_twin import FAMILIES
from urban_twin.twin.state import CellState

CONTEXT = [
    "https://uri.etsi.org/ngsi-ld/v1/ngsi-ld-core-context.jsonld",
    "https://raw.githubusercontent.com/smart-data-models/dataModel.Alert/master/context.jsonld",
]


def cell_to_entity(st: CellState, observed_at: datetime | None = None) -> dict:
    ts = (observed_at or datetime.now(UTC)).isoformat()
    boundary = [[lng, lat] for lat, lng in h3.cell_to_boundary(st.cell)]
    boundary.append(boundary[0])
    return {
        "id": f"urn:ngsi-ld:SituationalTwinCell:{st.cell}",
        "type": "SituationalTwinCell",
        "location": {"type": "GeoProperty", "value": {"type": "Polygon", "coordinates": [boundary]}},
        "eventBelief": {
            "type": "Property",
            "value": {fam: round(float(p), 4) for fam, p in zip(FAMILIES, st.belief)},
            "observedAt": ts,
        },
        "contextPrior": {"type": "Property", "value": {fam: round(float(p), 4) for fam, p in zip(FAMILIES, st.prior)}},
        "uncertainty": {"type": "Property", "value": round(st.entropy, 4), "unitCode": "C62"},
        "verificationStatus": {"type": "Property", "value": st.status},
        "confirmedFamily": {"type": "Property", "value": st.confirmed_family},
        "reportCount": {"type": "Property", "value": st.n_reports},
        "@context": CONTEXT,
    }
