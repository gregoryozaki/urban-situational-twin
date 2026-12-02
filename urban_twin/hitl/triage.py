"""Discrete-time replay of operator triage under limited human capacity.

Policies
  fifo        baseline: every report is validated in arrival order.
  confidence  reports ranked by the highest raw event confidence (text or image).
  cluster     spatial deduplication baseline: pending reports grouped by H3 cell, cells ranked by
              their highest raw report confidence; reports in confirmed cells are suppressed.
              No belief, context priors, decay or feedback (isolates the value of the twin state).
  twin        proposed twin: operators validate *cells* ranked by twin event belief; reports that
              fall in an already-verified cell are attached without a new validation, and cells
              below the deferral threshold are not pushed to the queue.
"""

from __future__ import annotations

from dataclasses import dataclass

import h3
import numpy as np

from urban_twin import FAMILIES
from urban_twin.ai.fusion import fuse
from urban_twin.sim.scenario import Scenario
from urban_twin.twin.state import SituationalTwin, TwinConfig

FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}


@dataclass
class TriageConfig:
    operators: int = 2
    service_min: float = 5.0
    operator_accuracy: float = 0.95
    defer_threshold: float = 0.50
    reopen_after_min: float = 120.0
    context_period_min: float = 10.0
    use_context: bool = True
    use_feedback: bool = True
    stage_noise_m: float = 0.05
    pending_mode: bool = True  # queue cells with unreviewed reports (same mechanics as `cluster`)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def run(
    sc: Scenario,
    policy: str,
    text_fam: np.ndarray,
    rng: np.random.Generator,
    cfg: TriageConfig | None = None,
    twin_cfg: TwinConfig | None = None,
) -> dict:
    cfg = cfg or TriageConfig()
    H = sc.cfg.horizon_min
    reports = sc.reports
    busy_until = np.zeros(cfg.operators)
    confirmed_at: dict[int, float] = {}
    validations = wasted = redundant = 0
    pending: list[int] = []  # report indices (report-level policies)
    next_r = 0
    by_id = {r.rid: r for r in reports}
    cl_pending: dict[str, list[int]] = {}
    cl_confirmed: set[str] = set()
    tw_pending: dict[str, list[str]] = {}

    def raw_score(i):
        r = reports[i]
        sc_ = 1 - text_fam[r.text_idx][FAM_IDX["NONE"]]
        if r.visual_probs is not None:
            sc_ = max(sc_, 1 - r.visual_probs[2])
        return sc_

    twin = None
    thr_est = {}
    if policy == "twin":
        twin = SituationalTwin(sc.cells, twin_cfg or TwinConfig(resolution=sc.cfg.resolution))
        thr_est = {c: thr + rng.normal(0, cfg.stage_noise_m) for c, thr in sc.riverside.items()}
        reopen_at: dict[str, float] = {}
        brier_acc, auroc_samples = [], []
        # passive naive maps (do not affect triage): decayed report count and decayed max raw confidence
        naive_obs: dict[str, list[tuple[float, float]]] = {}
        naive_samples = []
        ev_cells = {e.cell for e in sc.events}
        first_flag: dict[str, float] = {}
        first_report: dict[str, float] = {}

    def operator_verdict(has_event: bool) -> bool:
        return has_event if rng.random() < cfg.operator_accuracy else not has_event

    for t in np.arange(0, H, 1.0):
        truth = sc.truth(t)
        # ---------- arrivals -------------------------------------------------
        while next_r < len(reports) and reports[next_r].t_arrival <= t:
            r = reports[next_r]
            if policy == "twin":
                lik_t = text_fam[r.text_idx]
                lik_v = None
                if r.visual_probs is not None:
                    lik_v = r.visual_probs  # FLOOD_WATER, FIRE_SMOKE, OTHER == FLOOD, FIRE, NONE
                lik = fuse(np.full(3, 1 / 3), lik_t, lik_v)
                cell = twin.ingest_report(r.rid, r.lat, r.lon, t, lik * 3)
                if cell is not None and twin.cells[cell].status == "UNVERIFIED":
                    tw_pending.setdefault(cell, []).append(r.rid)
                if cell is not None:
                    naive_obs.setdefault(cell, []).append((t, raw_score(next_r)))
                    first_report.setdefault(cell, t)
            elif policy == "cluster":
                c = h3.latlng_to_cell(r.lat, r.lon, sc.cfg.resolution)
                if c not in cl_confirmed:
                    cl_pending.setdefault(c, []).append(next_r)
            else:
                pending.append(next_r)
            next_r += 1

        # ---------- context (sensor) priors -------------------------------------
        if policy == "twin" and cfg.use_context and t % cfg.context_period_min == 0:
            stage, rain = sc.stage(t), max(sc.rain(t - d) for d in (0, 120, 240, 360))
            for c in sc.cells:
                pf, pr = 0.01, 0.01
                if c in thr_est:
                    pf = 0.01 + 0.6 * _sigmoid((stage - thr_est[c]) / 0.08)
                if c in sc.flash_prone and rain:
                    pf = max(pf, 0.15)
                pr_hot = any(ht <= t <= ht + 240 and hc == c for ht, hc in sc.hotspots)
                if pr_hot:
                    pr = 0.3
                twin.set_context_prior(c, np.array([pf, pr, max(1 - pf - pr, 0.05)]))

        if policy == "twin":
            twin.advance(t)
            for c, ta in list(reopen_at.items()):
                if t >= ta:
                    twin.reopen(c)
                    del reopen_at[c]
            for c in ev_cells:
                if c not in first_flag and twin.cells[c].event_prob >= 0.5:
                    first_flag[c] = t
            if t % 30 == 0:
                y = np.array([1.0 if c in truth else 0.0 for c in sc.cells])
                p = np.array([twin.cells[c].event_prob for c in sc.cells])
                brier_acc.append(np.mean((p - y) ** 2))
                auroc_samples.append((p, y))
                hl = (twin_cfg or TwinConfig()).half_life_min
                cnt = np.array([sum(0.5 ** ((t - ta) / hl) for ta, _ in naive_obs.get(c, ())) for c in sc.cells])
                mx = np.array([max((sv * 0.5 ** ((t - ta) / hl) for ta, sv in naive_obs.get(c, ())), default=0.0) for c in sc.cells])
                silent = np.array([c not in first_report for c in sc.cells])
                stt = [twin.cells[c].status for c in sc.cells]
                mxo = np.where([x == "CONFIRMED" for x in stt], 1.0, np.where([x == "REJECTED" for x in stt], 0.0, mx))
                naive_samples.append((cnt, mx, silent, mxo))

        # ---------- operators ------------------------------------------------
        for k in range(cfg.operators):
            if busy_until[k] > t:
                continue
            if policy == "twin":
                if cfg.pending_mode:
                    cand = [twin.cells[c] for c in tw_pending if twin.cells[c].status == "UNVERIFIED"]
                else:
                    cand = [
                        s for s in twin.cells.values()
                        if s.status == "UNVERIFIED" and s.n_reports > 0 and s.event_prob >= cfg.defer_threshold
                    ]
                if not cand:
                    continue
                st = max(cand, key=lambda s: s.event_prob)
                if cfg.pending_mode:
                    st.report_ids = tw_pending.pop(st.cell)
                # The operator inspects the reports attached to the cell (photo, text, pin) and,
                # if they show a real ongoing event, confirms it at its true location.
                live = {
                    by_id[rid].event_idx for rid in st.report_ids
                    if by_id[rid].event_idx is not None and sc.events[by_id[rid].event_idx].t_start <= t < sc.events[by_id[rid].event_idx].t_end
                }
                has_ev = bool(live) or st.cell in truth
                validations += 1
                wasted += not has_ev
                busy_until[k] = t + cfg.service_min
                if operator_verdict(has_ev):
                    if has_ev:
                        for i, e in enumerate(sc.events):
                            if (i in live or (e.cell == st.cell and e.t_start <= t < e.t_end)) and i not in confirmed_at:
                                confirmed_at[i] = t + cfg.service_min
                        targets = {sc.events[i].cell: sc.events[i].family for i in live}
                        if st.cell in truth:
                            targets[st.cell] = truth[st.cell]
                        else:  # reports were mis-located (GPS noise): the operator moves them
                            st.report_ids, st.n_reports, st.belief = [], 0, st.prior.copy()
                        for c, f in targets.items():
                            if cfg.use_feedback:
                                twin.operator_decision(c, t, f)
                            else:
                                twin.cells[c].status = "CONFIRMED"
                    else:
                        if cfg.use_feedback:
                            twin.operator_decision(st.cell, t, None)
                        else:
                            st.status = "REJECTED"
                        reopen_at[st.cell] = t + (0.0 if cfg.pending_mode else cfg.reopen_after_min)
                else:  # operator error
                    if has_ev:
                        st.status = "REJECTED"
                        reopen_at[st.cell] = t + (0.0 if cfg.pending_mode else cfg.reopen_after_min)
                    else:
                        st.status = "CONFIRMED"
                        reopen_at[st.cell] = t + (0.0 if cfg.pending_mode else cfg.reopen_after_min)
            elif policy == "cluster":
                if not cl_pending:
                    continue
                cell = max(cl_pending, key=lambda c: max(raw_score(i) for i in cl_pending[c]))
                idxs = cl_pending.pop(cell)
                live = {
                    reports[i].event_idx for i in idxs
                    if reports[i].event_idx is not None and sc.events[reports[i].event_idx].t_start <= t < sc.events[reports[i].event_idx].t_end
                }
                has_ev = bool(live) or cell in truth
                validations += 1
                wasted += not has_ev
                busy_until[k] = t + cfg.service_min
                if operator_verdict(has_ev) and has_ev:
                    for i, e in enumerate(sc.events):
                        if (i in live or (e.cell == cell and e.t_start <= t < e.t_end)) and i not in confirmed_at:
                            confirmed_at[i] = t + cfg.service_min
                    for i in live:
                        cl_confirmed.add(sc.events[i].cell)
                        cl_pending.pop(sc.events[i].cell, None)
                    if cell in truth:
                        cl_confirmed.add(cell)
            else:
                if not pending:
                    continue
                if policy == "fifo":
                    idx = pending.pop(0)
                else:
                    j = max(range(len(pending)), key=lambda j: raw_score(pending[j]))
                    idx = pending.pop(j)
                r = reports[idx]
                ev = r.event_idx
                has_ev = ev is not None and sc.events[ev].t_end > t
                validations += 1
                busy_until[k] = t + cfg.service_min
                if not has_ev:
                    wasted += 1
                elif ev in confirmed_at:
                    redundant += 1
                elif operator_verdict(True):
                    confirmed_at[ev] = t + cfg.service_min

    ttc = np.array([confirmed_at[i] - sc.events[i].t_start for i in confirmed_at])
    n_ev = len(sc.events)
    short = [i for i, e in enumerate(sc.events) if e.kind != "riverside"]
    out = {
        "policy": policy,
        "events": n_ev,
        "reports": len(reports),
        "confirmed_frac": len(confirmed_at) / n_ev,
        "confirmed_short_frac": float(np.mean([i in confirmed_at for i in short])) if short else np.nan,
        "ttc_median_min": float(np.median(ttc)) if len(ttc) else np.nan,
        "within_60_frac": float(np.mean([(i in confirmed_at and confirmed_at[i] - sc.events[i].t_start <= 60) for i in range(n_ev)])),
        "within_60_short_frac": float(np.mean([(i in confirmed_at and confirmed_at[i] - sc.events[i].t_start <= 60) for i in short])),
        "validations": validations,
        "wasted_frac": wasted / max(validations, 1),
        "redundant_frac": redundant / max(validations, 1),
        "backlog_end": len(pending) + sum(len(v) for v in cl_pending.values()),
    }
    if policy == "twin":
        from sklearn.metrics import roc_auc_score
        P = np.concatenate([p for p, _ in auroc_samples])
        Y = np.concatenate([y for _, y in auroc_samples])
        out["twin_brier"] = float(np.mean(brier_acc))
        out["twin_auroc"] = float(roc_auc_score(Y, P))
        C = np.concatenate([a[0] for a in naive_samples])
        M = np.concatenate([a[1] for a in naive_samples])
        MO = np.concatenate([a[3] for a in naive_samples])
        S = np.concatenate([a[2] for a in naive_samples])
        out["count_auroc"] = float(roc_auc_score(Y, C))
        out["maxconf_auroc"] = float(roc_auc_score(Y, M))
        out["maxconf_brier"] = float(np.mean((M - Y) ** 2))
        out["maxconf_op_auroc"] = float(roc_auc_score(Y, MO))
        out["maxconf_op_brier"] = float(np.mean((MO - Y) ** 2))
        from urban_twin.ai.calibration import ece as _ece
        out["twin_ece"] = float(_ece(np.c_[1 - P, P], Y.astype(int)))
        out["maxconf_op_ece"] = float(_ece(np.c_[1 - MO, MO], Y.astype(int)))
        out["twin_brier_all"] = float(np.mean((P - Y) ** 2))
        # positives in cells that have not received any report yet
        out["silent_pos_frac"] = float(np.mean(S[Y == 1]))
        out["twin_recall_silent"] = float(np.mean(P[(Y == 1) & S] >= 0.5)) if np.any((Y == 1) & S) else np.nan
        out["twin_fpr_silent"] = float(np.mean(P[(Y == 0) & S] >= 0.5))
        out["twin_fp_cells_per_snapshot"] = float(np.sum((P >= 0.5) & (Y == 0) & S) / len(naive_samples))
        out["twin_fp_cells_all_per_snapshot"] = float(np.sum((P >= 0.5) & (Y == 0)) / len(naive_samples))
        # early warning: event cells flagged (belief >= 0.5) before their first report
        lead = {}
        for e in sc.events:
            if e.cell in first_flag and first_flag[e.cell] >= e.t_start - 60:
                fr = first_report.get(e.cell, np.inf)
                lead.setdefault(e.kind, []).append(fr - first_flag[e.cell])
        for k, v in lead.items():
            v = np.array(v)
            out[f"lead_{k}_before_frac"] = float(np.mean(v > 0))
            out[f"lead_{k}_median_min"] = float(np.median(np.minimum(v, 1e4)))
    out["ttc_all_min"] = [float(confirmed_at[i] - sc.events[i].t_start) if i in confirmed_at else None for i in range(n_ev)]
    return out
