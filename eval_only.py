#!/usr/bin/env python
"""Eval-only for the 345k unified run: loads results/8.7k_345k/saved_models/ctn/ctn.tar,
recomputes thresholds, val/test results, predictions and images. No training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import utils
from utils import *
from model import CTN
from dataloader import ECGWindowPaddingDataset, ECGWindowAlignedDataset, ecg_collate
from train_12ECG_classifier import (get_probs, compute_thresholds, load_best_model,
                                    save_predictions, generate_output_files,
                                    compute_beta_measures, load_weights,
                                    compute_challenge_metric)

CKPT = Path(__file__).resolve().parent / 'results/8.7k_345k/saved_models/ctn/ctn.tar'
RESULTS = Path(__file__).resolve().parent / 'results/8.7k_345k/saved_models/ctn'
OUTDIR = Path(__file__).resolve().parent / 'results/8.7k_345k'
SRC = Path(__file__).resolve().parent / 'unified_data'

torch.manual_seed(1)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1)

data_df = utils.data_df.copy()
data_df = data_df.sample(frac=1, random_state=1).reset_index(drop=True)
has_both = data_df['Patient'].apply(lambda p: (SRC / f'{p}.hea').exists() and (SRC / f'{p}.mat').exists())
data_df = data_df[has_both].reset_index(drop=True)
total = len(data_df)
trn_size, val_size = int(0.8 * total), int(0.1 * total)
val_df = data_df.iloc[trn_size:trn_size + val_size]
tst_df = data_df.iloc[trn_size + val_size:]
print(f'val={len(val_df)}, tst={len(tst_df)}', flush=True)

model = CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
            nb_feats, nb_demo, classes,
            lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
            downsample=downsample).to(device)
model = load_best_model(str(CKPT), model)
print(f'params: {sum(p.numel() for p in model.parameters()):,}', flush=True)

if padding == 'zero':
    valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
else:
    valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

probs, lbls = get_probs(model, valloader)
thrs = compute_thresholds(probs, lbls, RESULTS)
preds = (probs > thrs).astype(int)
fb, gb = compute_beta_measures(lbls, preds, beta)
gm = float(np.sqrt(fb * gb))
cm = float(compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class))
with open(RESULTS / 'val_results.csv', 'w') as f:
    f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
    f.write(f'{fb}, {gb}, {gm}, {cm}\n')
print(f'VAL: Fb={fb:.4f} Gb={gb:.4f} geom={gm:.4f} challenge={cm:.4f}', flush=True)

probs, lbls = get_probs(model, tstloader)
preds = (probs > thrs).astype(int)
fb, gb = compute_beta_measures(lbls, preds, beta)
gm = float(np.sqrt(fb * gb))
cm = float(compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class))
with open(RESULTS / 'tst_results.csv', 'w') as f:
    f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
    f.write(f'{fb}, {gb}, {gm}, {cm}\n')
print(f'TST: Fb={fb:.4f} Gb={gb:.4f} geom={gm:.4f} challenge={cm:.4f}', flush=True)

save_predictions(model, tstloader, OUTDIR / 'predictions')
generate_output_files(RESULTS, probs, lbls, preds, OUTDIR)
print('EVAL DONE', flush=True)
