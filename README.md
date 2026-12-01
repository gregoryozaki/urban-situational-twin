# Human-in-the-loop situational digital twin for urban flood and fire monitoring


This repository implements a twin that keeps a *probabilistic state of the city* that is synchronised by:

1. **Sensor context priors**: river stage (Rio Negro), rainfall and satellite fire hotspots;
2. **Citizen evidence**: calibrated text (BERTimbau) and image (MobileNetV3) outputs, fused as a product of experts;
3. **Operator decisions**: validations and rejections are high-reliability observations that update the twin (human-in-the-loop).

The state of each H3 cell is exposed as an **NGSI-LD** entity (`SituationalTwinCell`).

## Repository layout

```text
urban_twin/
  ai/         calibration (temperature scaling, ECE, risk-coverage), PoE fusion, NumPy BERT runtime
  twin/       situational twin state (per-cell belief, decay, context priors, operator feedback)
  hitl/       operator triage replay (FIFO, confidence, twin)
  sim/        semi-synthetic Manaus replay scenario
  interop/    NGSI-LD export
experiments/  01 logits · 02 calibration · 03 paired fusion · 04 replay · 05 figures · 06 NGSI-LD
results/      metrics (JSON/CSV) and figures
paper/        IEEE ICIT 2027 manuscript (LaTeX, English and Portuguese)
data/         frozen independent text set and measured visual-model statistics
```

## Reproducing the results

```bash
pip install -r requirements.txt
# model weights are not versioned: put the fine-tuned BERTimbau weights at
# models/bertimbau/model.safetensors (tokenizer/config files are included)
cd experiments
PYTHONPATH=.. python 01_text_logits.py      # BERTimbau logits on 270 held-out texts (NumPy, no PyTorch needed)
PYTHONPATH=.. python 02_text_calibration.py # temperature scaling, ECE, risk-coverage
PYTHONPATH=.. python 03_fusion_paired.py    # paired multimodal fusion
PYTHONPATH=.. python 04_replay.py 10        # 72-h Manaus replay, 10 seeds
PYTHONPATH=.. python 05_figures.py
PYTHONPATH=.. python 06_export_ngsild.py
```

## Development workflow

Git Flow (`main`, `develop`, `feat/*`) and gitmoji + Conventional Commits; see [CONTRIBUTING.md](CONTRIBUTING.md). CI runs lint, tests and builds the paper.

## License

MIT
