#!/usr/bin/env python
"""Phase 0.4: compute wide feats for patients missing from all_feats (chunked).
Usage: extract_feats.py <task_id> <n_tasks>. Writes partial CSV to scratch."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Compat: biosppy expects scipy.signal.<window> (removed in scipy>=1.13)
import scipy.signal as _ss
import scipy.signal.windows as _w
for _n in [n for n in dir(_w) if not n.startswith('_')]:
    if not hasattr(_ss, _n):
        setattr(_ss, _n, getattr(_w, _n))

import os
import numpy as _np
import pandas as pd
from scipy.io import loadmat
from WDLT.feats.features import Features

TASK, NTASKS = int(sys.argv[1]), int(sys.argv[2])
PROJ = str(Path(__file__).resolve().parent)
UNI = os.environ.get('ECG_DATA_DIR', os.path.join(PROJ, 'unified_data'))
OUT = os.environ.get('ECG_FEAT_OUT', f'ecg_feats_part_{TASK}.csv')

strat = pd.read_csv(os.path.join(PROJ, 'records_stratified_10_folds_v2.csv'), index_col=0)
have = set(pd.read_csv(
    os.path.join(PROJ, 'WDLT/feats/all_feats_ch_1.zip'),
    usecols=['filename'])['filename'].unique())
missing = sorted(set(strat['Patient'].astype(str)) - have)
chunk = missing[TASK::NTASKS]
print(f'task {TASK}/{NTASKS}: {len(chunk)} patients', flush=True)

# patient -> unified path lookup (basename index, built once)
import subprocess
loc = {}
for line in subprocess.run(['find', UNI, '-name', '*.mat'],
                            capture_output=True, text=True).stdout.split():
    loc[os.path.basename(line)[:-4]] = line

ref_cols = list(pd.read_csv(os.path.join(PROJ, 'WDLT/feats/all_feats_ch_1.zip'),
                            index_col=0, nrows=0).columns)
rows, fails = [], []
for i, pid in enumerate(chunk):
    try:
        p = loc.get(pid)
        if p is None:
            raise FileNotFoundError(pid)
        x = _np.asarray(loadmat(p)['val'], dtype=_np.float64)
        f = Features(data=x[1], fs=500,
                     feature_groups=['full_waveform_statistics',
                                     'heart_rate_variability_statistics',
                                     'template_statistics'])
        f.calculate_features(filter_bandwidth=[3, 45], show=False, channel=1,
                             normalize=True, polarity_check=True,
                             template_before=0.25, template_after=0.4)
        r = f.get_features().iloc[0].to_dict()
        r.pop('file_name', None)
        r['filename'] = pid
        r['channel'] = 1
        rows.append(r)
    except Exception as e:
        fails.append((pid, f'{type(e).__name__}: {e}'))
    if (i + 1) % 200 == 0:
        print(f'task {TASK}: {i + 1}/{len(chunk)} fails={len(fails)}', flush=True)

pd.DataFrame(rows, columns=ref_cols).to_csv(OUT, index=False)
print(f'task {TASK} DONE: {len(rows)} rows, {len(fails)} fails -> {OUT}', flush=True)
if fails:
    print('failures:', fails[:10], flush=True)
