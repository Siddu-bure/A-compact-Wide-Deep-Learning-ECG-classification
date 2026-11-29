import argparse
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from wfdb import processing

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).parent.resolve()

# Parameters
debug = False
patience = 10
window = 15*500
dropout_rate = 0.2
deepfeat_sz = 64
padding = 'zero' # 'zero', 'qrs', or 'none'
fs = 500
filter_bandwidth = [3, 45]
polarity_check = []
model_name = 'ctn'

# Transformer parameters
d_model = 64   # embedding size
nhead = 4       # number of heads
d_ff = 512     # feed forward layer size
num_layers = 4  # number of encoding layers

batch_size = 16
lstm_hidden = 16
lstm_layers = 1
downsample = 1   # paper-faithful ~20x pooling factor (Table 2); 1 = full-length (small run)

# Big-copy config (ECG_BIG=1).
if os.environ.get('ECG_BIG', '0') == '1':
    d_model = 256
    nhead = 8
    d_ff = 2048
    num_layers = 8
    batch_size = 32
    lstm_hidden = 256
    downsample = 20
    patience = 5

do_train = True
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

ch_idx = 1
nb_demo = 2
nb_feats = 20
thrs_per_class = False
class_weights = None

classes = sorted(['270492004', '164889003', '164890007', '426627000', '713427006',
                  '713426002', '445118002', '39732003', '164909002', '251146004',
                  '698252002', '10370003', '284470004', '427172004', '164947007',
                  '111975006', '164917005', '47665007', '59118001', '427393009',
                  '426177001', '426783006', '427084000', '63593006', '164934002',
                  '59931005', '17338001'])

char2dir = {
        'Q' : 'Training_2',
        'A' : 'Training_WFDB',
        'E' : 'WFDB',
        'S' : 'WFDB',
        'H' : 'WFDB',
        'I' : 'WFDB'
    }

data_df = pd.read_csv(PROJECT_DIR / 'records_filtered.csv', index_col=0)
if os.environ.get('ECG_43K', '0') == '1':
    # Full 43k cohort: official stratified rows (fold column reused verbatim).
    data_df = pd.read_csv(PROJECT_DIR / 'records_43k.csv', index_col=0)
    batch_size = 128  # A100-probed: 11.4 GB peak (job 445703), paper-exact batch
all_feats = pd.concat([pd.read_csv(f, index_col=0) for f in list((PROJECT_DIR / 'WDLT' / 'feats').glob(f'*/*all_feats_ch_{ch_idx}.zip'))])

leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
lead2idx = dict(zip(leads, range(len(leads))))

dx_mapping_scored = pd.read_csv(PROJECT_DIR / 'eval' / 'dx_mapping_scored.csv')
snomed2dx = dict(zip(dx_mapping_scored['SNOMED CT Code'].values, dx_mapping_scored['Dx']))

beta = 2
num_classes = len(classes)

weights_file = str(PROJECT_DIR / 'eval' / 'weights.csv')
normal_class = '426783006'
normal_index = classes.index(normal_class)
normal_lbl = [0. if i != normal_index else 1. for i in range(num_classes)]
equivalent_classes = [['713427006', '59118001'], ['284470004', '63593006'], ['427172004', '17338001']]

# Get feature names in order of importance (remove duration and demo)
feature_names = list(np.load(PROJECT_DIR / 'top_feats.npy'))
feature_names.remove('full_waveform_duration')
feature_names.remove('Age')
feature_names.remove('Gender_Male')

# Compute top feature means and stds
# Get top feats (exclude signal duration)
feats = all_feats[feature_names[:nb_feats]].values

# First, convert any infs to nans
feats[np.isinf(feats)] = np.nan

# Store feature means and stds
feat_means = np.nanmean(feats, axis=0)
feat_stds = np.nanstd(feats, axis=0)

def parse_demo(hdr_list):
    ''' Robust age/sex parse for headers of ANY length (17-19 lines across DBs).
    hdr_list: list of per-record header line-lists -> (ages, sexes) float arrays.
    Scans all lines for '# Age:' / '# Sex:' instead of fixed indices. '''
    ages, sexes = [], []
    for lines in hdr_list:
        age = 0.
        for l in lines:
            m = re.search(r'# Age:\s*(\d+)', l)
            if m:
                age = float(m.group(1))
                break
        if age == 0.:
            for l in lines:
                m = re.search(r': (\d+)\n', l)
                if m:
                    age = float(m.group(1))
                    break
        # Sanity cap: headers like '# Age: NaN' make the fallback regex grab
        # unrelated digits (e.g. 7e13) -> trillion-scale normalized ages.
        if not (0. < age <= 120.):
            age = 0.
        sexes.append(1. if any('Female' in l for l in lines) else 0.)
        ages.append(age)
    return np.array(ages), np.array(sexes)

def get_age(hdrs):
    ''' Get list of ages as integers from list of hdrs '''
    hs = []
    for h in hdrs:
        res = re.search(r': (\d+)\n', h)
        if res is None:
            hs.append(0)
        else:
            hs.append(float(res.group(1)))
    return np.array(hs)
