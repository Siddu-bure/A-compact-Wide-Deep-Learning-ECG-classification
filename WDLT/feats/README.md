# feats/ — our wide-feature subsystem (WDLT)

Integrated into WDLT as the feature pipeline feeding the 22 wide feats.
Imported as `from WDLT.feats.features import *`; tables load from `WDLT/feats/*/`.

## Theirs (original team, Nov 2020, untouched — all of it)
- `features.py` — `Features` orchestrator (filter → beat detection → statistics)
- `full_waveform_statistics.py`, `heart_rate_variability_statistics.py`,
  `template_statistics.py` — the three feature groups
- `pyeeg/`, `utils/` — signal-processing helpers
- `CPSC-Extra/`, `Georgia/`, `PTB-XL/`, `PTB/`, `StPetersburg/` — precomputed
  `all_feats_ch_1.zip` tables (one stats row per patient, lead II)

## WDLT (usage, no code changes — none needed)
- `utils.py` (repo root) concatenates the zips into `all_feats`; `top_feats.npy`
  (random-forest ranking) selects the top 20; `dataloader.py` looks up, NaN-fills
  and z-scores them into the 22 wide feats (+ age/sex) that bypass all deep layers.
- Proof the pipeline is ours end-to-end: per-patient predictions using these feats
  live in `output/345k_4layers/predictions/` (877 files) and
  `output/big_11m/ctn/fold_*/predictions/`.
