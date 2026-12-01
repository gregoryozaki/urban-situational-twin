"""Extract BERTimbau logits on the frozen independent test set (270 public-source texts)."""

import json
from pathlib import Path

import numpy as np

from urban_twin.ai.bert_numpy import NumpyBertClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "bertimbau"
DATA = ROOT / "data" / "independent_test_v1.jsonl"
OUT = ROOT / "results" / "text_logits_independent.npz"


def main() -> None:
    clf = NumpyBertClassifier(MODEL_DIR)
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    y = np.array([clf.labels.index(r["target_label"]) for r in rows])
    logits = clf.logits([r["text"] for r in rows])
    acc = float((logits.argmax(1) == y).mean())
    print(json.dumps({"n": len(y), "accuracy": acc}))
    np.savez(OUT, logits=logits, y=y, labels=np.array(clf.labels), ids=np.array([r["sample_id"] for r in rows]))


if __name__ == "__main__":
    main()
