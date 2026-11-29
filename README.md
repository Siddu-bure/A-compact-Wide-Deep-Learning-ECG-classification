# A Compact Wide & Deep NN–LSTM–Transformer for 12-Lead ECG Classification

A compact re-implementation and extension of the wide-and-deep transformer entry
that won the **PhysioNet/Computing in Cardiology Challenge 2020**. We replace the
reference's convolutional downsampling with a parameter-free average pool and add
explicit recurrence (LSTM) before the Transformer encoder. With **345,709
parameters** — roughly **40× fewer** than the 13.6M-parameter reference — a single
model beats the reference test score, and a 3-fold ensemble on the full 43k
multi-hospital cohort reaches **0.5774**.

[**Website**](https://vercel.com/new/git-import) ·
[**Website**](https://vercel.com/new/git-import?project=https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification) ·
[**Dataset**](../../releases) ·
[**Paper**](paper/WideDeep_LSTM_Transformer_ECG.pdf) ·
[**Slides**](docs/BTP_Presentation.pdf)

## Results

| Cohort | Model | Test challenge score |
|---|---|---|
| 8.7k (CPSC) | 345k single | **0.538** |
| 8.7k (CPSC) | 11M 3-fold fine ensemble | **0.564** |
| **43k (6 hospitals)** | **345k 3-fold fine ensemble** | **0.5774** |
| Reference (PRNA, 13.6M) | wide + deep transformer | 0.533 |

43k folds 3/4/6 reach best validation AUROC **0.9064 / 0.9106 / 0.9143**;
single-fold test scores are 0.5140 / 0.5015. Mean-vote ensemble: 0.5737.
Fine-tuned thresholds: 0.5774 on the 12,933-patient test union (+0.044 over the
reference).

## Method

```
raw 12-lead ECG ──► average-pool ×20 ──► linear projection ──► LSTM
                                                              │
                                                              ▼
                                              Transformer encoder (4 layers)
                                                              │
wide features (22) ───────────────────────────────────────────┴──► MLP ──► 27 classes
```

- **Wide branch** — 22 hand-crafted features (20 random-forest-selected ECG
  statistics + age/sex), z-scored and fed directly to the classifier.
- **Deep branch** — parameter-free average-pool downsampling, per-timestep linear
  projection, LSTM, then a Transformer encoder.
- **Compact model** — d_model 64, 4 layers, 4 heads, LSTM hidden 16, batch 16.
- **Full-width model** — d_model 256, 8 layers, 8 heads, LSTM hidden 256.

## Repository layout

```
*.py                  our pipeline (must stay at repo root: PROJECT_DIR = this dir)
WDLT/feats/           wide-feature subsystem + precomputed per-hospital tables
eval/                 challenge scoring metric (inherited, BSD-2 — see NOTICE)
slurm_codes/          Slurm job scripts
results/              score CSVs, thresholds, per-patient predictions, curves
docs/  paper/         presentation and paper (PDF + PPTX)
app/ components/      Next.js website (deployed on Vercel)
records_*.csv         cohort metadata and 10-fold split
top_feats.npy         random-forest feature ranking
```

Inherited components (`eval/`, `WDLT/feats/`, metadata CSVs) are vendored so the
pipeline runs end-to-end from a fresh clone. They keep their original BSD-2
license; see [NOTICE](NOTICE).

## Quickstart

Requires Python 3.10+ and PyTorch. Use your own GPU; nothing here is tied to a
specific cluster.

```bash
git clone https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification.git
cd A-compact-Wide-Deep-Learning-ECG-classification

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data

Raw waveforms are **not** redistributed. Download the Challenge 2020 data from
PhysioNet and convert it to the expected `unified_data/` layout:

```bash
# https://physionet.org/content/challenge-2020/1.0.2/
# Each record needs <Patient>.hea + <Patient>.mat in unified_data/.
```

Cohort metadata, fold assignments, the random-forest ranking and the extracted
wide features ship in the [dataset release](../../releases). Put them at the repo
root, or point the code at them with `ECG_DATA_DIR`.

### Train

```bash
# 8.7k cohort, 345k model
python train_12ECG_classifier.py unified_data/ results/8.7k_345k/

# 43k cohort, 345k model, one fold
ECG_FOLD=3 python train_43k_fold_345k.py unified_data/ results/43k_345k/

# 43k cohort, 11M weighted model
ECG_FOLD=3 python train_43k_fold_11M.py unified_data/ results/43k_11m/
```

On a cluster, submit the matching script in `slurm_codes/` instead. Edit the
partition, GPU and environment lines for your site.

### Evaluate and ensemble

```bash
python eval_only.py            # thresholds, val/test scores, predictions, curves
python per_class_eval.py       # 27-class metric table
python ensemble_mean.py        # mean-vote ensemble
python ensemble_fine.py        # fine-tuned per-class thresholds
```

Key environment variables: `ECG_BIG` (0 = 345k, 1 = 11M), `ECG_43K`, `ECG_FOLD`,
`ECG_DOWNSAMPLE`, `ECG_PATIENCE`, `ECG_OUTDIR`.

## Dataset

The [dataset release](../../releases) contains:

- `records_43k.csv` — 43,217 patients, 27 diagnostic labels, age, sex, fold
- `records_stratified_10_folds_v2.csv` — 10-fold split
- `records_filtered.csv` — 8.7k CPSC cohort
- `top_feats.npy` — random-forest ranking of wide features
- `WDLT/feats/*/all_feats_ch_1.zip` — precomputed wide features per hospital
- `results/` — per-patient predictions, score CSVs, thresholds
- model checkpoints (345k, folds 3/4/6 + 8.7k)

Derived data follows the Challenge's ODC-BY 1.0 terms. Cite PhysioNet.

## Citation

```bibtex
@inproceedings{bure2026compact,
  title     = {A Compact Wide and Deep NN--LSTM--Transformer Network for 12-Lead ECG Classification},
  author    = {Bure, Siddardha and Sake, Akshay and Das, Debasis},
  year      = {2026},
  note      = {Indian Institute of Technology Jodhpur}
}
```

## License

Our code: MIT (see [LICENSE](LICENSE)). Inherited components: BSD-2 (see
[NOTICE](NOTICE)).

---

## Deploy to Vercel (optional but recommended)

1.  Open <https://vercel.com/new/git-import>
2.  Paste the repo URL: `https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification`
3.  Framework: **Next.js** (auto-detected)
4.  Click **Deploy**
5.  After deploy, replace `https://your-vercel-url.vercel.app` in `app/layout.jsx` line 26 with your actual URL, and update `README.md` line 11.

The site is fully static (Next.js `output: "export"`), so it will deploy in seconds with zero config.
