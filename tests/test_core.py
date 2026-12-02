import h3
import numpy as np

from urban_twin import FAMILIES
from urban_twin.ai.calibration import ece, fit_temperature, softmax
from urban_twin.ai.fusion import fuse, rule_fusion, text_family_probs
from urban_twin.interop.ngsild import cell_to_entity
from urban_twin.twin.state import SituationalTwin


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    true_logits = rng.normal(0, 1, (2000, 3))
    true_logits[np.arange(2000), y] += 1.5
    T = fit_temperature(true_logits * 3.0, y)  # logits inflated 3x -> T close to 3
    assert T > 1.5
    assert ece(softmax(true_logits * 3.0, T), y) < ece(softmax(true_logits * 3.0), y)


def test_poe_fusion_agreement_and_flat_modalities():
    text = np.array([0.8, 0.1, 0.1])
    img = np.array([0.9, 0.05, 0.05])
    p = fuse(np.full(3, 1 / 3), text, img)
    assert p[0] > max(text[0], img[0])
    assert np.allclose(fuse(np.full(3, 1 / 3), text, None), text)


def test_insufficient_info_is_uninformative():
    labels = ["COBRADE_1_2_1_0_0", "INSUFFICIENT_INFO"]
    fam = text_family_probs(np.array([[0.0, 1.0]]), labels)
    assert np.allclose(fam, 1 / 3)


def test_rule_fusion():
    assert rule_fusion("COBRADE_1_2_1_0_0", "FLOOD_WATER") == "FLOOD"
    assert rule_fusion("COBRADE_1_2_1_0_0", "FIRE_SMOKE") == "CONFLICT"
    assert rule_fusion("INSUFFICIENT_INFO", None) == "PARTIAL"


def _twin():
    c = h3.latlng_to_cell(-3.1019, -60.0250, 8)
    return c, SituationalTwin(sorted(h3.grid_disk(c, 2)))


def test_report_raises_belief_and_decays():
    c, tw = _twin()
    lat, lon = h3.cell_to_latlng(c)
    tw.ingest_report("r1", lat, lon, 0.0, np.array([3.0, 0.01, 0.01]))
    hi = tw.cells[c].event_prob
    assert hi > 0.1  # one uncorroborated report stays below the triage threshold
    tw.ingest_report("r2", lat, lon, 0.0, np.array([3.0, 0.01, 0.01]))
    hi = tw.cells[c].event_prob
    assert hi > 0.5
    tw.advance(24 * 60)
    assert tw.cells[c].event_prob < hi / 4


def test_operator_feedback_and_ngsild():
    c, tw = _twin()
    before = tw.cells[c].belief[FAMILIES.index("FIRE")]
    tw.operator_decision(c, 0.0, "FIRE")
    st = tw.cells[c]
    assert st.status == "CONFIRMED" and st.belief[FAMILIES.index("FIRE")] > 30 * before
    ent = cell_to_entity(st)
    assert ent["type"] == "SituationalTwinCell" and ent["verificationStatus"]["value"] == "CONFIRMED"
    assert ent["location"]["value"]["type"] == "Polygon"


def test_insufficient_info_is_neutral_under_induced_prior():
    from urban_twin.ai.fusion import TEXT_TO_FAMILY, text_family_probs

    labels = list(TEXT_TO_FAMILY)
    p = np.zeros((1, len(labels)))
    p[0, labels.index("INSUFFICIENT_INFO")] = 1.0
    pi = np.array([3, 4, 1]) / 8
    lik = text_family_probs(p, labels, spread=pi) / pi
    assert np.allclose(lik, lik[0, 0])
