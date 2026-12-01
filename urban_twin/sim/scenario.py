"""Semi-synthetic replay scenario for Manaus (AM, Brazil).

Ground-truth events are generated on an H3 grid around downtown Manaus: (i) riverside flooding
driven by a rising Rio Negro stage, (ii) flash flooding (alagamentos) after a convective storm,
and (iii) urban/vegetation fires. Citizen reports are emitted by active cells and by a background
process of false/irrelevant reports. Each report carries a *real* BERTimbau output on a held-out
public-source text and a visual output sampled from the measured MobileNetV3 confusion behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import h3
import numpy as np

CENTER = (-3.1019, -60.0250)  # downtown Manaus
RIVER_LAT = -3.128  # cells south of this latitude are treated as riverside (Rio Negro margin)


@dataclass
class Event:
    cell: str
    family: str
    t_start: float
    t_end: float
    kind: str


@dataclass
class Report:
    rid: str
    t_created: float
    t_arrival: float
    lat: float
    lon: float
    true_cell: str
    true_family: str  # family of the cell at creation time (NONE for false reports)
    event_idx: int | None
    text_idx: int
    visual_label: str | None
    visual_probs: np.ndarray | None


@dataclass
class ScenarioConfig:
    horizon_min: float = 72 * 60
    k_ring: int = 10
    resolution: int = 8
    stage_start: float = 28.6
    stage_end: float = 29.9
    rain_start: float = 20 * 60
    rain_end: float = 23 * 60
    n_flash_cells: int = 14
    n_fires: int = 10
    report_rate_per_h: float = 1.2  # per active cell
    false_rate_per_h: float = 3.0  # whole city
    photo_prob: float = 0.85
    insufficient_prob: float = 0.15
    gps_sigma_m: float = 250.0
    offline_prob: float = 0.3
    offline_mean_delay_min: float = 45.0
    hotspot_detect_prob: float = 0.5
    hotspot_lag_min: float = 180.0


@dataclass
class Scenario:
    cfg: ScenarioConfig
    cells: list[str]
    riverside: dict[str, float]  # cell -> flooding stage threshold
    flash_prone: set[str]
    events: list[Event]
    reports: list[Report]
    hotspots: list[tuple[float, str]] = field(default_factory=list)

    def stage(self, t: float) -> float:
        c = self.cfg
        return c.stage_start + (c.stage_end - c.stage_start) * min(1.0, t / c.horizon_min)

    def rain(self, t: float) -> float:
        return 1.0 if self.cfg.rain_start <= t <= self.cfg.rain_end else 0.0

    def truth(self, t: float) -> dict[str, str]:
        out = {}
        for e in self.events:
            if e.t_start <= t < e.t_end:
                out[e.cell] = e.family
        return out


class VisualNoiseModel:
    """Samples MobileNetV3 outputs from its measured test confusion matrix and error confidences."""

    LABELS = ("FLOOD_WATER", "FIRE_SMOKE", "OTHER")

    def __init__(self, confusion: np.ndarray, error_conf: np.ndarray, rng: np.random.Generator):
        self.rows = confusion / confusion.sum(axis=1, keepdims=True)
        self.err_conf = error_conf
        self.rng = rng

    def sample(self, true_label: str) -> tuple[str, np.ndarray]:
        i = self.LABELS.index(true_label)
        j = self.rng.choice(3, p=self.rows[i])
        conf = self.rng.beta(30, 1.2) if i == j else self.rng.choice(self.err_conf)
        conf = float(np.clip(conf, 0.34, 0.9999))
        p = np.full(3, (1 - conf) / 2)
        p[j] = conf
        return self.LABELS[j], p


FAMILY_TO_VISUAL = {"FLOOD": "FLOOD_WATER", "FIRE": "FIRE_SMOKE", "NONE": "OTHER"}


def _jitter(lat: float, lon: float, sigma_m: float, rng) -> tuple[float, float]:
    dlat = rng.normal(0, sigma_m) / 111_320
    dlon = rng.normal(0, sigma_m) / (111_320 * np.cos(np.radians(lat)))
    return lat + dlat, lon + dlon


def build(
    seed: int,
    text_pools: dict[str, np.ndarray],
    visual: VisualNoiseModel,
    cfg: ScenarioConfig | None = None,
) -> Scenario:
    """text_pools: family -> indices of independent-test texts ('FLOOD','FIRE','OTHER','INSUFFICIENT')."""
    cfg = cfg or ScenarioConfig()
    rng = np.random.default_rng(seed)
    visual.rng = rng
    center = h3.latlng_to_cell(*CENTER, cfg.resolution)
    cells = sorted(h3.grid_disk(center, cfg.k_ring))
    latlng = {c: h3.cell_to_latlng(c) for c in cells}

    riverside = {c: float(rng.uniform(28.9, 29.85)) for c in cells if latlng[c][0] < RIVER_LAT}
    inland = [c for c in cells if c not in riverside]
    flash = set(rng.choice(inland, size=cfg.n_flash_cells, replace=False).tolist())

    events: list[Event] = []
    stage = lambda t: cfg.stage_start + (cfg.stage_end - cfg.stage_start) * min(1.0, t / cfg.horizon_min)
    ts = np.linspace(0, cfg.horizon_min, 721)
    for c, thr in riverside.items():
        above = ts[np.array([stage(t) for t in ts]) >= thr]
        if len(above):
            events.append(Event(c, "FLOOD", float(above[0]), cfg.horizon_min, "riverside"))
    for c in flash:
        start = cfg.rain_start + rng.uniform(15, 90)
        events.append(Event(c, "FLOOD", start, start + rng.uniform(120, 360), "flash"))
    fire_cells = rng.choice([c for c in inland if c not in flash], size=cfg.n_fires, replace=False)
    hotspots = []
    for c in fire_cells:
        start = rng.uniform(60, cfg.horizon_min - 300)
        events.append(Event(str(c), "FIRE", start, start + rng.uniform(60, 240), "fire"))
        if rng.random() < cfg.hotspot_detect_prob:
            hotspots.append((start + cfg.hotspot_lag_min * rng.uniform(0.3, 1.0), str(c)))

    reports: list[Report] = []

    def make_report(t: float, cell: str, fam: str, ev_idx: int | None, false_kind: str | None = None) -> None:
        lat, lon = _jitter(*latlng[cell], cfg.gps_sigma_m, rng)
        if false_kind == "misperception":  # e.g. smoke from a controlled burn, puddle after rain
            tf = rng.choice(["FLOOD", "FIRE"])
            text_idx = int(rng.choice(text_pools[tf]))
            vtrue = "OTHER"
        elif false_kind == "insufficient" or rng.random() < cfg.insufficient_prob:
            text_idx = int(rng.choice(text_pools["INSUFFICIENT"]))
            vtrue = FAMILY_TO_VISUAL[fam]
        else:
            text_idx = int(rng.choice(text_pools["OTHER" if fam == "NONE" else fam]))
            vtrue = FAMILY_TO_VISUAL[fam]
        vl, vp = visual.sample(vtrue) if rng.random() < cfg.photo_prob else (None, None)
        delay = rng.exponential(cfg.offline_mean_delay_min) if rng.random() < cfg.offline_prob else rng.uniform(0, 1)
        reports.append(Report(f"r{len(reports)}", t, t + delay, lat, lon, cell, fam, ev_idx, text_idx, vl, vp))

    for k, e in enumerate(events):
        n = rng.poisson(cfg.report_rate_per_h * (e.t_end - e.t_start) / 60)
        # diminishing reports over a long event (people stop reporting known floods)
        n = min(n, 12)
        for t in np.sort(e.t_start + rng.exponential(60, size=n)):
            if t < min(e.t_end, cfg.horizon_min):
                make_report(float(t), e.cell, e.family, k)
    n_false = rng.poisson(cfg.false_rate_per_h * cfg.horizon_min / 60)
    for t in rng.uniform(0, cfg.horizon_min, n_false):
        cell = str(rng.choice(cells))
        kind = rng.choice(["irrelevant", "insufficient", "misperception"], p=[0.5, 0.25, 0.25])
        make_report(float(t), cell, "NONE", None, kind)

    reports.sort(key=lambda r: r.t_arrival)
    return Scenario(cfg, cells, riverside, flash, events, reports, sorted(hotspots))
