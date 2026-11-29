#!/usr/bin/env python
"""Per-class (27 findings) evaluation of the 43k 345k 3-fold fine ensemble.

Loads the three fold checkpoints, scores the held-out test union (folds {3,4,6})
exactly as ensemble_fine.py, applies the frozen fine thresholds, and writes a
per-class metrics table (support, AUROC, precision, recall, F1) plus a
probability/label dump for reuse.

Outputs (to $ECG_OUTDIR):
  per_class_test.csv     -- 27 rows, one per scored finding
  per_class_probs.npz    -- probs, labels, classes
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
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
OUTDIR = PROJ / os.environ.get('ECG_OUTDIR', 'results/43k_345k')
FOLDS = [3, 4, 6]
W = load_weights(weights_file, classes)
downsample = int(os.environ.get('ECG_DOWNSAMPLE', downsample))
torch.manual_seed(1)

def fresh_big():
    return CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
               nb_feats, nb_demo, classes,
               lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
               downsample=downsample).to(device)

models = []
for f in FOLDS:
    m = load_best_model(str(OUTDIR / 'saved_models' / 'ctn' / f'fold_{f}' / 'ctn.tar'), fresh_big())
    m.eval()
    models.append(m)
print(f'loaded folds {FOLDS}', flush=True)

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

thrs = np.loadtxt(str(OUTDIR / 'ensemble_fine_thrs.txt'))
tst_df = data[data.fold.isin(FOLDS)].reset_index(drop=True)
print(f'union test patients: {len(tst_df)}', flush=True)
tloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=SRC),
                     batch_size=32, shuffle=False, num_workers=0, collate_fn=ecg_collate)
probs, lbls = mean_probs(tloader)
preds = (probs > thrs).astype(int)

dx = pd.read_csv(PROJ / 'eval' / 'dx_mapping_scored.csv')
name = dict(zip(dx['SNOMED CT Code'].astype(str), dx['Dx']))
abbr = dict(zip(dx['SNOMED CT Code'].astype(str), dx['Abbreviation']))

rows = []
for j, cd in enumerate(classes):
    y, pr, bi = lbls[:, j], probs[:, j], preds[:, j]
    tp = int(((bi == 1) & (y == 1)).sum()); fp = int(((bi == 1) & (y == 0)).sum()); fn = int(((bi == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, pr) if (y.min() == 0 and y.max() == 1) else float('nan')
    rows.append(dict(code=cd, name=name.get(cd, cd), abbr=abbr.get(cd, ''), support=int(y.sum()),
                     predicted=int(bi.sum()), TP=tp, FP=fp, FN=fn,
                     precision=prec, recall=rec, F1=f1, AUROC=auc, threshold=float(thrs[j])))
df = pd.DataFrame(rows).sort_values('support', ascending=False)
df.to_csv(OUTDIR / 'per_class_test.csv', index=False)
np.savez(OUTDIR / 'per_class_probs.npz', probs=probs, labels=lbls, classes=np.array(classes), thrs=thrs)

fb, gb = compute_beta_measures(lbls, preds, beta)
cm = float(compute_challenge_metric(W, lbls, preds, classes, normal_class))
ev = df.dropna(subset=['AUROC'])
print(f'test union patients={len(tst_df)}  challenge={cm:.4f}  Fb={fb:.4f}  Gb={gb:.4f}', flush=True)
print(f'macro AUROC ({len(ev)}/{len(df)} evaluable) = {ev.AUROC.mean():.4f}', flush=True)
print(f'macro F1    ({len(ev)}/{len(df)} evaluable) = {ev.F1.mean():.4f}', flush=True)
print(df.to_string(index=False, formatters={'AUROC': '{:.3f}'.format, 'F1': '{:.3f}'.format,
                                            'precision': '{:.3f}'.format, 'recall': '{:.3f}'.format}), flush=True)
print('DONE', flush=True)
