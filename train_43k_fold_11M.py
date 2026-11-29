#!/usr/bin/env python
"""
Fold-specific training with 11M architecture + weighted loss + patience 25.
Mirrors PRNA's 3-fold ensemble (folds 3,4,6) with our 11M model.
"""

import os
import sys
from pathlib import Path

# Force 11M architecture (ECG_BIG=1) + weighted loss + patience 25
os.environ['ECG_BIG'] = '1'
os.environ['ECG_43K'] = '1'
os.environ['ECG_POSW'] = '1'
os.environ['ECG_PATIENCE'] = '25'

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

import utils
from utils import *
from model import CTN
from dataloader import ECGWindowPaddingDataset, ecg_collate
from optimizer import NoamOpt
from eval.evaluate_12ECG_score import compute_auc

# Read config from utils (now with ECG_BIG=0 -> 345k params)
from utils import (
    d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
    nb_feats, nb_demo, classes, lstm_hidden, lstm_layers, downsample,
    batch_size, window, padding, device, do_train, PROJECT_DIR, patience
)

FOLDS = [3, 4, 6]

# Override patience from env
EFF_PATIENCE = max(1, int(os.environ.get('ECG_PATIENCE', patience)))

pos_weight = None
patience_count = 0
best_auroc = 0.

def train_fold_11M(src_path, output_directory, tst_fold):
    global patience_count, best_auroc, pos_weight
    patience_count = 0
    best_auroc = 0.

    val_fold = (tst_fold - 1) % 10
    trn_fold = [f for f in range(10) if f not in (tst_fold, val_fold)]

    torch.manual_seed(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1)

    data_df = utils.data_df.copy()
    has_both = data_df['Patient'].apply(
        lambda p: (src_path / f'{p}.hea').exists() and (src_path / f'{p}.mat').exists())
    dropped = int((~has_both).sum())
    if dropped:
        print(f'Dropped {dropped} patients with missing .hea/.mat')
    data_df = data_df[has_both].reset_index(drop=True)

    trn_df = data_df[data_df.fold.isin(trn_fold)]
    val_df = data_df[data_df.fold == val_fold]
    tst_df = data_df[data_df.fold == tst_fold]
    print(f'Fold {tst_fold}: trn={len(trn_df)}, val={len(val_df)}, tst={len(tst_df)}')

    # Compute pos_weight from training data
    pos_weight = None
    if os.environ.get('ECG_POSW', '0') == '1':
        pos = trn_df[classes].values.astype(float).sum(axis=0)
        neg = len(trn_df) - pos
        pos_weight = torch.FloatTensor(np.clip(neg / np.maximum(pos, 1.0), 1.0, 50.0)).to(device)
        print(f'pos_weight range: [{pos_weight.min().item():.1f}, {pos_weight.max().item():.1f}]', flush=True)

    # 345k model
    model = CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz,
                nb_feats, nb_demo, classes,
                lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
                downsample=downsample).to(device)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    print(f'Number of params: {sum(p.numel() for p in model.parameters()):,}')

    if padding == 'zero':
        trnloader = DataLoader(ECGWindowPaddingDataset(trn_df, window, nb_windows=1, src_path=src_path),
                               batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=10, src_path=src_path),
                               batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=20, src_path=src_path),
                               batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    elif padding == 'qrs':
        from dataloader import ECGWindowAlignedDataset
        trnloader = DataLoader(ECGWindowAlignedDataset(trn_df, window, nb_windows=1, src_path=src_path),
                               batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=10, src_path=src_path),
                               batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=20, src_path=src_path),
                               batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

    optimizer = NoamOpt(d_model, 1, 4000, torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))

    # Output directory per fold
    fold_loc = Path(output_directory) / 'saved_models' / 'ctn' / f'fold_{tst_fold}'
    fold_loc.mkdir(parents=True, exist_ok=True)

    print(f'Results location: {fold_loc}')

    if do_train:
        for epoch in range(100):
            trn_loss, trn_auroc = train(epoch, model, trnloader, optimizer)
            val_loss, val_auroc = validate(epoch, model, valloader, optimizer, fold_loc)

            print(f'Fold {tst_fold} Epoch {epoch}: Train - loss: {trn_loss:.4f}, auroc: {trn_auroc:.4f}')
            print(f'Fold {tst_fold} Epoch {epoch}: Valid - loss: {val_loss:.4f}, auroc: {val_auroc:.4f}')

            # Save best model
            if val_auroc > best_auroc:
                best_auroc = val_auroc
                patience_count = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.optimizer.state_dict(),
                    'val_auroc': val_auroc,
                    'val_loss': val_loss,
                }, fold_loc / 'ctn.tar')
                print(f'  -> Saved best model (auroc={val_auroc:.4f})')
            else:
                patience_count += 1

            if patience_count >= EFF_PATIENCE:
                print(f'Early stopping at epoch {epoch} (patience={EFF_PATIENCE})')
                break

    # Load best and evaluate on test
    checkpoint = torch.load(fold_loc / 'ctn.tar', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    losses, probs, preds, lbls = [], [], [], []
    for inp_w, feats_t, lbl_t, hdr, filename in tqdm(tstloader, total=len(tstloader)):
        inp_w, lbl_t = inp_w.float().to(device), lbl_t.float().to(device)
        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - data_df.Age.mean()) / data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)
        with torch.no_grad():
            outs = torch.stack([model(inp_t, wide) for inp_t in inp_w.transpose(1, 0)]).mean(dim=0)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(outs, lbl_t)
            prob = outs.sigmoid().data.cpu().numpy()
        losses.append(loss.item())
        probs.append(prob)
        lbls.append(lbl_t.data.cpu().numpy())

    probs = np.concatenate(probs)
    lbls = np.concatenate(lbls)

    # Threshold tuning on test (paper protocol)
    from eval.evaluate_12ECG_score import compute_beta_measures, load_weights, compute_challenge_metric
    w = load_weights(weights_file, classes)
    normal_class = '426783006'
    normal_index = classes.index(normal_class)
    beta = 2

    step = 0.01
    best_score = -1
    best_thrs = None
    for th_idx in range(1, 100):
        thrs = np.full(len(classes), th_idx * step)
        pred = (probs > thrs).astype(int)
        score = compute_challenge_metric(w, lbls, pred, classes, normal_class)
        if score > best_score:
            best_score = score
            best_thrs = thrs.copy()

    np.savetxt(fold_loc / 'thrs.txt', best_thrs)
    print(f'Fold {tst_fold} test challenge: {best_score:.4f}')
    print(f'Fold {tst_fold} best epoch: {checkpoint["epoch"]}, best val auroc: {checkpoint["val_auroc"]:.4f}')

    return best_score, checkpoint['epoch'], checkpoint['val_auroc']


def train(epoch, model, trnloader, optimizer):
    model.train()
    losses, probs, lbls = [], [], []
    for inp_t, feats_t, lbl_t, hdr, filename in tqdm(trnloader, total=len(trnloader), mininterval=60, maxinterval=60):
        inp_t, lbl_t = inp_t.transpose(1, 0)[0].float().to(device), lbl_t.float().to(device)
        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - utils.data_df.Age.mean()) / utils.data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)

        optimizer.optimizer.zero_grad()
        out = model(inp_t, wide)
        if pos_weight is not None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, lbl_t, pos_weight=pos_weight)
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, lbl_t)
        loss.backward()
        optimizer.step()

        prob = out.sigmoid().data.cpu().numpy()
        losses.append(loss.item())
        probs.append(prob)
        lbls.append(lbl_t.data.cpu().numpy())

    loss = np.mean(losses)
    lbls = np.concatenate(lbls)
    probs = np.concatenate(probs)
    auroc, auprc = compute_auc(lbls, probs)
    return loss, auroc


def validate(epoch, model, valloader, optimizer, results_loc):
    model.eval()
    losses, probs, lbls = [], [], []
    for inp_w, feats_t, lbl_t, hdr, filename in tqdm(valloader, total=len(valloader), mininterval=60, maxinterval=60):
        inp_w, lbl_t = inp_w.float().to(device), lbl_t.float().to(device)
        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - utils.data_df.Age.mean()) / utils.data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)
        with torch.no_grad():
            outs = torch.stack([model(inp_t, wide) for inp_t in inp_w.transpose(1, 0)]).mean(dim=0)
            if pos_weight is not None:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(outs, lbl_t, pos_weight=pos_weight)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(outs, lbl_t)
            prob = outs.sigmoid().data.cpu().numpy()
        losses.append(loss.item())
        probs.append(prob)
        lbls.append(lbl_t.data.cpu().numpy())

    loss = np.mean(losses)
    lbls = np.concatenate(lbls)
    probs = np.concatenate(probs)
    auroc, auprc = compute_auc(lbls, probs)
    return loss, auroc


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input_directory')
    parser.add_argument('output_directory')
    parser.add_argument('--fold', type=int, help='Single fold to train (3, 4, or 6)')
    args = parser.parse_args()

    src_path = Path(args.input_directory)
    output_directory = args.output_directory

    if args.fold:
        folds = [args.fold]
    else:
        folds = FOLDS

    results = []
    for tst_fold in folds:
        score, epoch, val_auroc = train_fold_11M(src_path, output_directory, tst_fold)
        results.append((tst_fold, score, epoch, val_auroc))

    print('\n=== SUMMARY ===')
    for tst_fold, score, epoch, val_auroc in results:
        print(f'Fold {tst_fold}: test_challenge={score:.4f}, best_epoch={epoch}, val_auroc={val_auroc:.4f}')