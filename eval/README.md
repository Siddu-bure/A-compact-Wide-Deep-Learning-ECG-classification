# eval/ — ownership and contents

## Theirs (original team, Nov 2020, untouched)
- `evaluate_12ECG_score.m` — MATLAB reference implementation
- `evaluate_12ECG_score.py` — official Python metric code (AUROC, Fβ/Gβ, weighted Challenge metric) **except one compatibility fix noted below**
- `weights.csv` — clinical misclassification weights used by the Challenge metric
- `dx_mapping_scored.csv` / `dx_mapping_unscored.csv` — SNOMED code lists
- `__init__.py`

## Ours (modifications + outputs)
- `evaluate_12ECG_score.py`: `np.bool` → `bool` (5 sites) for NumPy ≥ 1.24 compatibility — no metric logic changed.
- `our_scores/` — OUR measured results in the official metric format:
  - `val_345k.csv` (0.5069), `tst_345k.csv` (0.5377) — WDLT-345k single model
  - `ensemble_or.csv` (0.4636), `ensemble_mean.csv` (0.5269), `ensemble_fine.csv` (**0.5639**) — WDLT-11M ensembles
  - Reference to beat: paper team test **0.533**
