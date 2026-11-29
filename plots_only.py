#!/usr/bin/env python
"""Plots-only rerun: test get_probs once + training_curves.png. Metrics/CSVs already done."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

import utils
from utils import *
from model import CTN
from dataloader import ECGWindowPaddingDataset, ECGWindowAlignedDataset, ecg_collate
from train_12ECG_classifier import get_probs, generate_output_files, load_best_model

CKPT = Path(__file__).resolve().parent / 'results/8.7k_345k/saved_models/ctn/ctn.tar'
RESULTS = Path(__file__).resolve().parent / 'results/8.7k_345k/saved_models/ctn'
OUTDIR = Path(__file__).resolve().parent / 'results/8.7k_345k'
SRC = Path(__file__).resolve().parent / 'unified_data'

torch.manual_seed(1)
data_df = utils.data_df.copy()
data_df = data_df.sample(frac=1, random_state=1).reset_index(drop=True)
has_both = data_df['Patient'].apply(lambda p: (SRC / f'{p}.hea').exists() and (SRC / f'{p}.mat').exists())
data_df = data_df[has_both].reset_index(drop=True)
total = len(data_df)
trn_size, val_size = int(0.8 * total), int(0.1 * total)
tst_df = data_df.iloc[trn_size + val_size:]

model = CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
            nb_feats, nb_demo, classes,
            lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
            downsample=downsample).to(device)
model = load_best_model(str(CKPT), model)

if padding == 'zero':
    tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
else:
    tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=30, src_path=SRC), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

probs, lbls = get_probs(model, tstloader)
thrs = np.loadtxt(str(RESULTS / 'thrs.txt'))
preds = (probs > thrs).astype(int)
generate_output_files(RESULTS, probs, lbls, preds, OUTDIR)
print('PLOTS DONE', flush=True)
