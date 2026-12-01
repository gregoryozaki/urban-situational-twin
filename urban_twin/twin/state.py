"""Situational twin state: a belief over event families for every H3 cell of the city.

The twin is synchronised by three kinds of observations:
  * context (sensor) priors   -> river stage, rainfall and fire hotspots set p(e | c)
  * citizen reports           -> calibrated multimodal likelihoods, tempered by reporter reliability
  * operator decisions        -> high-reliability observations that close the human-in-the-loop
Belief relaxes back to the context prior with a configurable half-life when no evidence arrives.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import h3
import numpy as np

from urban_twin import FAMILIES
from urban_twin.ai.fusion import fuse

NONE = FAMILIES.index("NONE")


@dataclass
class CellState:
    cell: str
    prior: np.ndarray
    belief: np.ndarray
    last_t: float = 0.0
    n_reports: int = 0
    status: str = "UNVERIFIED"  # UNVERIFIED | CONFIRMED | REJECTED
    confirmed_family: str | None = None
    report_ids: list[str] = field(default_factory=list)

    @property
    def event_prob(self) -> float:
        return float(1.0 - self.belief[NONE])

    @property
    def entropy(self) -> float:
        p = np.clip(self.belief, 1e-12, 1)
        return float(-(p * np.log(p)).sum() / np.log(len(p)))


@dataclass
class TwinConfig:
    resolution: int = 8
    base_prior: tuple[float, float, float] = (0.01, 0.01, 0.98)
    half_life_min: float = 180.0
    report_reliability: float = 0.6  # exponent tempering crowd likelihoods
    neighbour_weight: float = 0.25  # spill-over of a report to its k=1 ring (GPS noise)
    operator_reliability: float = 0.97


class SituationalTwin:
    def __init__(self, cells: list[str], config: TwinConfig | None = None):
        self.cfg = config or TwinConfig()
        p0 = np.array(self.cfg.base_prior, dtype=float)
        self.cells: dict[str, CellState] = {c: CellState(c, p0.copy(), p0.copy()) for c in cells}

    # ---- context / sensors -------------------------------------------------
    def set_context_prior(self, cell: str, prior: np.ndarray) -> None:
        st = self.cells[cell]
        old = st.prior
        st.prior = np.asarray(prior, dtype=float) / np.sum(prior)
        # Re-base the belief: swap the old prior for the new one (Bayes-consistent).
        st.belief = fuse(st.prior, st.belief, train_prior=old)

    # ---- temporal dynamics -------------------------------------------------
    def _decay(self, st: CellState, t: float) -> None:
        dt = max(0.0, t - st.last_t)
        if dt == 0 or st.status != "UNVERIFIED":
            st.last_t = t
            return
        lam = 0.5 ** (dt / self.cfg.half_life_min)
        st.belief = lam * st.belief + (1 - lam) * st.prior
        st.last_t = t

    def advance(self, t: float) -> None:
        for st in self.cells.values():
            self._decay(st, t)

    # ---- crowd evidence ----------------------------------------------------
    def _apply_likelihood(self, st: CellState, lik: np.ndarray, weight: float) -> None:
        lik = np.clip(lik, 1e-6, 1.0) ** weight
        post = st.belief * lik
        st.belief = post / post.sum()

    def ingest_report(self, report_id: str, lat: float, lon: float, t: float, likelihood: np.ndarray) -> str | None:
        """likelihood: fused, calibrated p(e | text, image) / p_train(e), over FAMILIES."""
        cell = h3.latlng_to_cell(lat, lon, self.cfg.resolution)
        if cell not in self.cells:
            return None
        st = self.cells[cell]
        self._decay(st, t)
        st.n_reports += 1
        st.report_ids.append(report_id)
        if st.status == "UNVERIFIED":
            self._apply_likelihood(st, likelihood, self.cfg.report_reliability)
        for nb in h3.grid_ring(cell, 1):
            if nb in self.cells and self.cells[nb].status == "UNVERIFIED":
                self._decay(self.cells[nb], t)
                self._apply_likelihood(self.cells[nb], likelihood, self.cfg.report_reliability * self.cfg.neighbour_weight)
        return cell

    # ---- human in the loop -------------------------------------------------
    def operator_decision(self, cell: str, t: float, family: str | None) -> None:
        """family=None means the operator rejected the cell (no event)."""
        st = self.cells[cell]
        self._decay(st, t)
        r = self.cfg.operator_reliability
        k = FAMILIES.index(family) if family else NONE
        lik = np.full(len(FAMILIES), (1 - r) / (len(FAMILIES) - 1))
        lik[k] = r
        post = st.belief * lik
        st.belief = post / post.sum()
        st.status = "CONFIRMED" if family else "REJECTED"
        st.confirmed_family = family

    def reopen(self, cell: str) -> None:
        self.cells[cell].status = "UNVERIFIED"

    def snapshot(self) -> np.ndarray:
        return np.stack([self.cells[c].belief for c in self.cells])
