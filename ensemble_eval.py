#!/usr/bin/env python
"""Ensemble eval: 3 big-copy fold-models (3/4/6) over union test set, OR-combined
paper-style (positive if ANY model says positive). Writes ensemble_results.csv."""
import sys
from pathlib import Path
import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import utils
from utils import *
from model import CTN
from dataloader import ECGWindowPaddingDataset, ecg_collate
from train_12ECG_classifier import load_best_model
from utils import parse_demo
from eval.evaluate_12ECG_score import compute_beta_measures, load_weights, compute_challenge_metric

PROJ = Path(__file__).resolve().parent
SRC = PROJ / 'unified_data'
OUTDIR = PROJ / os.environ.get('ECG_OUTDIR', 'results/8.7k_11m')
MODEL_BASE = OUTDIR
FOLDS = [3, 4, 6]

torch.manual_seed(1)
# Fresh CTN per fold (big-copy config) + per-fold thresholds; no shared weights.
def fresh_big():
    return CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
               nb_feats, nb_demo, classes,
               lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
               downsample=downsample).to(device)

models, thrs = [], []
for f in FOLDS:
    m = load_best_model(str(MODEL_BASE / 'saved_models' / 'ctn' / f'fold_{f}' / 'ctn.tar'), fresh_big())
    m.eval()
    models.append(m)
    thrs.append(np.loadtxt(str(MODEL_BASE / 'saved_models' / 'ctn' / f'fold_{f}' / 'thrs.txt')))
print(f'loaded folds {FOLDS}, params each: {sum(p.numel() for p in models[0].parameters()):,}', flush=True)

data = utils.data_df.copy()
has_both = data['Patient'].apply(lambda p: (SRC / f'{p}.hea').exists() and (SRC / f'{p}.mat').exists())
data = data[has_both].reset_index(drop=True)
tst_df = data[data.fold.isin(FOLDS)].reset_index(drop=True)
print(f'union test patients: {len(tst_df)}', flush=True)

loader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=SRC),
                    batch_size=32, shuffle=False, num_workers=0, collate_fn=ecg_collate)

all_probs, all_preds, all_lbls = [], [], []
for inp_w, feats_t, lbl_t, hdr, filename in tqdm(loader, total=len(loader)):
    inp_w, lbl_t = inp_w.float().to(device), lbl_t.float().to(device)
    _ages, _sexes = parse_demo(hdr)
    age_t = torch.FloatTensor((_ages[None].T - data.Age.mean()) / data.Age.std())
    sex_t = torch.FloatTensor(_sexes[None].T)
    wide = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)
    fold_probs, fold_preds = [], []
    with torch.no_grad():
        for model, thr in zip(models, thrs):
            outs = torch.stack([model(inp_t, wide) for inp_t in inp_w.transpose(1, 0)]).mean(dim=0)
            prob = outs.sigmoid().data.cpu().numpy()
            fold_probs.append(prob)
            fold_preds.append(prob > thr)
    all_probs.append(np.mean(fold_probs, axis=0))
    all_preds.append(np.any(fold_preds, axis=0).astype(int))
    all_lbls.append(lbl_t.data.cpu().numpy())

probs = np.concatenate(all_probs)
preds = np.concatenate(all_preds)
lbls = np.concatenate(all_lbls)
fb, gb = compute_beta_measures(lbls, preds, beta)
gm = float(np.sqrt(fb * gb))
cm = float(compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class))
with open(OUTDIR / 'ensemble_or_results.csv', 'w') as f:
    f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
    f.write(f'{fb}, {gb}, {gm}, {cm}\n')
print(f'ENSEMBLE: Fb={fb:.4f} Gb={gb:.4f} geom={gm:.4f} challenge={cm:.4f}', flush=True)
