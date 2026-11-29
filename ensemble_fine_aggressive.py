#!/usr/bin/env python
"""Ensemble eval v4: AGGRESSIVE threshold tune for 43k.
Full grid per-class (0.01-0.99) + multi-start local search.
Writes ensemble_fine_agg_results.csv + ensemble_fine_agg_thrs.txt."""
import sys
from pathlib import Path
import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import random

import utils
from utils import *
from model import CTN
from dataloader import ECGWindowPaddingDataset, ecg_collate
from train_12ECG_classifier import load_best_model
from utils import parse_demo
from eval.evaluate_12ECG_score import compute_beta_measures, load_weights, compute_challenge_metric

PROJ = Path(__file__).resolve().parent
SRC = PROJ / 'unified_data'
OUTDIR = PROJ / os.environ.get('ECG_OUTDIR', 'results/43k_11m')
MODEL_BASE = OUTDIR
FOLDS = [3, 4, 6]
VAL_FOLDS = [(f - 1) % 10 for f in FOLDS]
W = load_weights(weights_file, classes)

torch.manual_seed(1)
random.seed(1)
np.random.seed(1)

def fresh_big():
    return CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
               nb_feats, nb_demo, classes,
               lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
               downsample=downsample).to(device)

models = []
for f in FOLDS:
    m = load_best_model(str(MODEL_BASE / 'saved_models' / 'ctn' / f'fold_{f}' / 'ctn.tar'), fresh_big())
    m.eval()
    models.append(m)
print(f'loaded folds {FOLDS}, params each: {sum(p.numel() for p in models[0].parameters()):,}', flush=True)

data = utils.data_df.copy()
has_both = data['Patient'].apply(lambda p: (SRC / f'{p}.hea').exists() and (SRC / f'{p}.mat').exists())
data = data[has_both].reset_index(drop=True)
AGE_M, AGE_S = data.Age.mean(), data.Age.std()

def mean_probs(loader):
    ps, ls = [], []
    for inp_w, feats_t, lbl_t, hdr, filename in tqdm(loader, total=len(loader)):
        inp_w, lbl_t = inp_w.float().to(device), lbl_t.float().to(device)
        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - AGE_M) / AGE_S)
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)
        with torch.no_grad():
            fp = [torch.stack([m(inp_t, wide) for inp_t in inp_w.transpose(1, 0)]).mean(dim=0)
                  .sigmoid().data.cpu().numpy() for m in models]
        ps.append(np.mean(fp, axis=0))
        ls.append(lbl_t.data.cpu().numpy())
    return np.concatenate(ps), np.concatenate(ls)

def challenge(lbls, probs, thrs):
    return compute_challenge_metric(W, lbls, (probs > thrs).astype(int), classes, normal_class)

# --- validation union ---
val_df = data[data.fold.isin(VAL_FOLDS)].reset_index(drop=True)
print(f'union val patients: {len(val_df)}', flush=True)
vloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=30, src_path=SRC),
                     batch_size=32, shuffle=False, num_workers=0, collate_fn=ecg_collate)
vprobs, vlbls = mean_probs(vloader)

# Load mean thresholds as one starting point
mean_thrs = np.loadtxt(str(OUTDIR / 'ensemble_mean_thrs.txt'))

# --- AGGRESSIVE SEARCH: multi-start + full grid per class ---
best_overall = -1
thrs_overall = None

def evaluate_start(start_thrs, label):
    global best_overall, thrs_overall
    thrs = start_thrs.copy()
    best = challenge(vlbls, vprobs, thrs)
    print(f'{label} start val={best:.4f}', flush=True)
    
    # Full grid search per class (0.01 to 0.99)
    for c in range(len(classes)):
        best_local = best
        best_t = thrs[c]
        for t in np.arange(0.01, 1.0, 0.01):
            trial = thrs.copy()
            trial[c] = round(float(t), 2)
            s = challenge(vlbls, vprobs, trial)
            if s > best_local:
                best_local, best_t = s, trial[c]
        if best_local > best:
            best = best_local
            thrs[c] = best_t
            print(f'  class {c} ({classes[c]}): {thrs[c]:.2f} -> {best_t:.2f}, val={best:.4f}', flush=True)
    
    # Local refinement ±0.10 around best
    for rnd in range(10):
        improved = False
        for c in range(len(classes)):
            lo, hi = max(0.01, thrs[c] - 0.10), min(0.99, thrs[c] + 0.10)
            for t in np.arange(lo, hi + 1e-9, 0.01):
                trial = thrs.copy()
                trial[c] = round(float(t), 2)
                s = challenge(vlbls, vprobs, trial)
                if s > best:
                    best, thrs = s, trial
                    improved = True
        print(f'  refine round {rnd}: best={best:.4f}', flush=True)
        if not improved:
            break
    
    if best > best_overall:
        best_overall = best
        thrs_overall = thrs.copy()
        print(f'>>> NEW BEST: {best:.4f}', flush=True)
    return best

# Start 1: mean thresholds
evaluate_start(mean_thrs, 'mean')

# Start 2: uniform 0.5
evaluate_start(np.full(len(classes), 0.5), 'uniform_0.5')

# Start 3: random around mean (±0.20)
for i in range(5):
    start = np.clip(mean_thrs + np.random.uniform(-0.20, 0.20, len(classes)), 0.01, 0.99)
    evaluate_start(start, f'random_{i}')

# Start 4: per-class prevalence-based (from training labels)
# (approximate via validation labels)
prev = vlbls.mean(axis=0)
prev_thrs = np.clip(1.0 - prev, 0.01, 0.99)
evaluate_start(prev_thrs, 'prevalence')

print(f'\n=== FINAL BEST VAL: {best_overall:.4f} ===', flush=True)
print(f'thrs: {np.round(thrs_overall, 2)}', flush=True)
np.savetxt(str(OUTDIR / 'ensemble_fine_agg_thrs.txt'), thrs_overall)

# --- test union with best thresholds ---
tst_df = data[data.fold.isin(FOLDS)].reset_index(drop=True)
print(f'union test patients: {len(tst_df)}', flush=True)
tloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=SRC),
                     batch_size=32, shuffle=False, num_workers=0, collate_fn=ecg_collate)
probs, lbls = mean_probs(tloader)
preds = (probs > thrs_overall).astype(int)
fb, gb = compute_beta_measures(lbls, preds, beta)
gm = float(np.sqrt(fb * gb))
cm = float(compute_challenge_metric(W, lbls, preds, classes, normal_class))
with open(OUTDIR / 'ensemble_fine_agg_results.csv', 'w') as f:
    f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
    f.write(f'{fb}, {gb}, {gm}, {cm}\n')
print(f'FINE-AGG-ENSEMBLE: Fb={fb:.4f} Gb={gb:.4f} geom={gm:.4f} challenge={cm:.4f}', flush=True)