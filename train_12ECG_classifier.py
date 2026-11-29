#!/usr/bin/env python

import os
import sys
import re
import math
import argparse

import numpy as np
import pandas as pd
from pathlib import Path

import wfdb
from wfdb import processing

from scipy.io import loadmat
from tqdm import tqdm
from scipy.signal import decimate, resample
from biosppy.signals import ecg
from biosppy.signals.tools import filter_signal

from eval.evaluate_12ECG_score import evaluate_12ECG_score, compute_auc
from eval.evaluate_12ECG_score import compute_beta_measures, load_weights, compute_challenge_metric

import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset

from tensorboardX import SummaryWriter
from model import CTN
from dataloader import ECGWindowAlignedDataset, ECGWindowPaddingDataset, ecg_collate
from optimizer import NoamOpt

import utils
from utils import *

patience_count = 0
best_auroc = 0.
pos_weight = None  # per-class BCE pos_weight for imbalance; set in train_fold when ECG_POSW=1

def _eff_patience():
    """Early-stop patience, env-overridable (default from utils)."""
    try:
        return max(1, int(os.environ.get('ECG_PATIENCE', patience)))
    except (TypeError, ValueError):
        return patience

FOLDS = [3, 4, 6]  # paper/code-exact final folds (same as BACKUP_ORIGINAL)

def train_12ECG_classifier(input_directory, output_directory):
    src_path = Path(input_directory)
    if os.environ.get('ECG_BIG', '0') == '1':
        only = os.environ.get('ECG_FOLD', '').strip()
        folds = [int(only)] if only else FOLDS
        for tst_fold in folds:
            train_fold(src_path, output_directory, tst_fold)
    else:
        train_unified(src_path, output_directory)

def train_unified(src_path, output_directory):
    global patience_count, best_auroc
    patience_count = 0
    best_auroc = 0.

    torch.manual_seed(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1)

    data_df = utils.data_df.copy()
    data_df = data_df.sample(frac=1, random_state=1).reset_index(drop=True)
    # Drop patients missing .hea or .mat (e.g. Q1960 has .hea but no .mat upstream)
    has_both = data_df['Patient'].apply(
        lambda p: (src_path / f'{p}.hea').exists() and (src_path / f'{p}.mat').exists())
    dropped = int((~has_both).sum())
    if dropped:
        print(f'Dropped {dropped} patients with missing .hea/.mat (e.g. {data_df.loc[~has_both, "Patient"].tolist()[:5]})')
    data_df = data_df[has_both].reset_index(drop=True)
    total = len(data_df)
    trn_size = int(0.8 * total)
    val_size = int(0.1 * total)
    tst_size = total - trn_size - val_size

    trn_df = data_df.iloc[:trn_size]
    val_df = data_df.iloc[trn_size:trn_size+val_size]
    tst_df = data_df.iloc[trn_size+val_size:]

    print(f'Data splits: trn={len(trn_df)}, val={len(val_df)}, tst={len(tst_df)}')
    print(f'Total patients: {total}')

    model = CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz, nb_feats, nb_demo, classes, lstm_hidden=lstm_hidden, lstm_layers=lstm_layers, downsample=downsample).to(device)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    print(f'Number of params: {sum([p.data.nelement() for p in model.parameters()])}')

    if padding == 'zero':
        trnloader = DataLoader(ECGWindowPaddingDataset(trn_df, window, nb_windows=1, src_path=src_path), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=10, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=20, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    elif padding == 'qrs':
        trnloader = DataLoader(ECGWindowAlignedDataset(trn_df, window, nb_windows=1, src_path=src_path), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=10, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=20, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

    optimizer = NoamOpt(d_model, 1, 4000, torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))

    results_loc, sw = create_experiment_directory(output_directory)
    start_log(results_loc)

    print(f'Results location: {results_loc}')

    if do_train:
        for epoch in range(100):
            trn_loss, trn_auroc = train(epoch, model, trnloader, optimizer)
            val_loss, val_auroc = validate(epoch, model, valloader, optimizer, results_loc)
            write_log(results_loc, epoch, trn_loss, trn_auroc, val_loss, val_auroc)
            print(f'Train - loss: {trn_loss:.4f}, auroc: {trn_auroc:.4f}')
            print(f'Valid - loss: {val_loss:.4f}, auroc: {val_auroc:.4f}')

            sw.add_scalar('trn/loss', trn_loss, epoch)
            sw.add_scalar('trn/auroc', trn_auroc, epoch)
            sw.add_scalar('val/loss', val_loss, epoch)
            sw.add_scalar('val/auroc', val_auroc, epoch)

            if patience_count >= _eff_patience():
                print(f'Early stopping invoked at epoch #{epoch}')
                break

    model = load_best_model(str(f'{results_loc}/{model_name}.tar'), model)

    if padding == 'zero':
        valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    elif padding == 'qrs':
        valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

    probs, lbls = get_probs(model, valloader)
    thrs = compute_thresholds(probs, lbls, results_loc)

    f_beta_measure, g_beta_measure = compute_beta_measures(lbls, (probs > thrs).astype(int), beta)
    geom_mean = np.sqrt(f_beta_measure*g_beta_measure)
    challenge_metric = compute_challenge_metric(load_weights(weights_file, classes), lbls, (probs > thrs).astype(int), classes, normal_class)

    with open(f'{results_loc}/val_results.csv', 'w') as f:
        f.write(f'Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
        f.write(f'{f_beta_measure}, {g_beta_measure}, {geom_mean}, {challenge_metric}\n')

    print(f'Validation metrics:')
    print('Fbeta_measure:', f_beta_measure)
    print('Gbeta_measure:', g_beta_measure)
    print('Geometric Mean:', geom_mean)
    print('Challenge_metric:', challenge_metric)

    probs, lbls = get_probs(model, tstloader)
    preds = (probs > thrs).astype(int)

    f_beta_measure, g_beta_measure = compute_beta_measures(lbls, preds, beta)
    geom_mean = np.sqrt(f_beta_measure*g_beta_measure)
    challenge_metric = compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class)

    with open(f'{results_loc}/tst_results.csv', 'w') as f:
        f.write(f'Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
        f.write(f'{f_beta_measure}, {g_beta_measure}, {geom_mean}, {challenge_metric}\n')

    print(f'Test metrics:')
    print('Fbeta_measure:', f_beta_measure)
    print('Gbeta_measure:', g_beta_measure)
    print('Geometric Mean:', geom_mean)
    print('Challenge_metric:', challenge_metric)

    save_predictions(model, tstloader, Path(output_directory) / 'predictions')
    generate_output_files(results_loc, probs, lbls, preds, output_directory)

    sw.close()
    return model

def train_fold(src_path, output_directory, tst_fold):
    """Paper/code-exact fold training: 8 trn folds, 1 val, 1 held-out test (BACKUP_ORIGINAL scheme)."""
    global patience_count, best_auroc
    patience_count = 0
    best_auroc = 0.

    torch.manual_seed(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1)

    val_fold = (tst_fold - 1) % 10
    trn_fold = np.delete(np.arange(10), [val_fold, tst_fold])
    print('trn:', trn_fold)
    print('val:', val_fold)
    print('tst:', tst_fold)

    data = utils.data_df.copy()
    has_both = data['Patient'].apply(
        lambda p: (src_path / f'{p}.hea').exists() and (src_path / f'{p}.mat').exists())
    dropped = int((~has_both).sum())
    if dropped:
        print(f'Dropped {dropped} patients with missing .hea/.mat')
    data = data[has_both].reset_index(drop=True)

    trn_df = data[data.fold.isin(trn_fold)]
    val_df = data[data.fold == val_fold]
    tst_df = data[data.fold == tst_fold]
    print(f'Data splits: trn={len(trn_df)}, val={len(val_df)}, tst={len(tst_df)}')

    global pos_weight
    pos_weight = None
    if os.environ.get('ECG_POSW', '0') == '1':
        pos = trn_df[classes].values.astype(float).sum(axis=0)
        neg = len(trn_df) - pos
        pos_weight = torch.FloatTensor(np.clip(neg / np.maximum(pos, 1.0), 1.0, 50.0)).to(device)
        print(f'pos_weight range: [{pos_weight.min().item():.1f}, {pos_weight.max().item():.1f}]', flush=True)

    model = CTN(d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz, nb_feats, nb_demo, classes, lstm_hidden=lstm_hidden, lstm_layers=lstm_layers, downsample=downsample).to(device)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    print(f'Number of params: {sum([p.data.nelement() for p in model.parameters()])}')

    if padding == 'zero':
        trnloader = DataLoader(ECGWindowPaddingDataset(trn_df, window, nb_windows=1, src_path=src_path), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=10, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=20, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    elif padding == 'qrs':
        trnloader = DataLoader(ECGWindowAlignedDataset(trn_df, window, nb_windows=1, src_path=src_path), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ecg_collate)
        valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=10, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=20, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

    optimizer = NoamOpt(d_model, 1, 4000, torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))

    results_loc, sw = create_experiment_directory(output_directory)
    fold_loc = create_fold_dir(results_loc, tst_fold)

    start_epoch = 0
    if os.environ.get('ECG_RESUME', '0') == '1':
        ckpt_path = str(f'{fold_loc}/{model_name}.tar')
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.optimizer.load_state_dict(ckpt['optim_state_dict'])
            best_auroc = ckpt.get('best_auroc', best_auroc)
            start_epoch = int(ckpt.get('epoch', -1)) + 1
            optimizer._step = start_epoch * max(1, len(trnloader))
            patience_count = 0
            print(f'Resumed fold {tst_fold} from epoch {start_epoch} '
                  f'(best_auroc={best_auroc:.4f}, NoamOpt._step={optimizer._step})', flush=True)
        else:
            print(f'ECG_RESUME=1 but no checkpoint at {ckpt_path}; training from scratch', flush=True)
    start_log(fold_loc, tst_fold)
    print(fold_loc)

    if do_train:
        for epoch in range(start_epoch, 100):
            trn_loss, trn_auroc = train(epoch, model, trnloader, optimizer)
            val_loss, val_auroc = validate(epoch, model, valloader, optimizer, fold_loc)
            write_log(fold_loc, tst_fold, epoch, trn_loss, trn_auroc, val_loss, val_auroc)
            print(f'Train - loss: {trn_loss:.4f}, auroc: {trn_auroc:.4f}')
            print(f'Valid - loss: {val_loss:.4f}, auroc: {val_auroc:.4f}')
            sw.add_scalar(f'{tst_fold}/trn/loss', trn_loss, epoch)
            sw.add_scalar(f'{tst_fold}/trn/auroc', trn_auroc, epoch)
            sw.add_scalar(f'{tst_fold}/val/loss', val_loss, epoch)
            sw.add_scalar(f'{tst_fold}/val/auroc', val_auroc, epoch)
            if patience_count >= _eff_patience():
                print(f'Early stopping invoked at epoch #{epoch}')
                break

    model = load_best_model(str(f'{fold_loc}/{model_name}.tar'), model)

    if padding == 'zero':
        valloader = DataLoader(ECGWindowPaddingDataset(val_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowPaddingDataset(tst_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
    elif padding == 'qrs':
        valloader = DataLoader(ECGWindowAlignedDataset(val_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)
        tstloader = DataLoader(ECGWindowAlignedDataset(tst_df, window, nb_windows=30, src_path=src_path), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ecg_collate)

    probs, lbls = get_probs(model, valloader)
    thrs = compute_thresholds(probs, lbls, fold_loc)
    preds = (probs > thrs).astype(int)
    f_beta_measure, g_beta_measure = compute_beta_measures(lbls, preds, beta)
    geom_mean = np.sqrt(f_beta_measure * g_beta_measure)
    challenge_metric = compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class)
    with open(fold_loc / f'val_{val_fold}_results.csv', 'w') as f:
        f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
        f.write(f'{f_beta_measure}, {g_beta_measure}, {geom_mean}, {challenge_metric}\n')
    print(f'Validation metrics, fold {val_fold}: challenge_metric={challenge_metric:.4f}')

    probs, lbls = get_probs(model, tstloader)
    preds = (probs > thrs).astype(int)
    f_beta_measure, g_beta_measure = compute_beta_measures(lbls, preds, beta)
    geom_mean = np.sqrt(f_beta_measure * g_beta_measure)
    challenge_metric = compute_challenge_metric(load_weights(weights_file, classes), lbls, preds, classes, normal_class)
    with open(fold_loc / f'tst_{tst_fold}_results.csv', 'w') as f:
        f.write('Fbeta_measure, Gbeta_measure, geom_mean, challenge_metric\n')
        f.write(f'{f_beta_measure}, {g_beta_measure}, {geom_mean}, {challenge_metric}\n')
    print(f'Test metrics, fold {tst_fold}: challenge_metric={challenge_metric:.4f}')

    save_predictions(model, tstloader, fold_loc / 'predictions')
    generate_output_files(fold_loc, probs, lbls, preds, fold_loc)

    sw.close()
    return model

def compute_thresholds(probs, lbls, results_loc):
    step = 0.02
    scores = []
    w = load_weights(weights_file, classes)
    for thr in np.arange(0., 1., step):
        preds = (probs > thr).astype(int)
        challenge_metric = compute_challenge_metric(w, lbls, preds, classes, normal_class)
        scores.append(challenge_metric)
    scores = np.array(scores)
    idxs = np.argmax(scores, axis=0)
    thrs = np.array([idxs*step])
    np.savetxt(str(f'{results_loc}/thrs.txt'), thrs)
    np.savetxt(str(f'{results_loc}/feat_means.txt'), utils.feat_means)
    np.savetxt(str(f'{results_loc}/feat_stds.txt'), utils.feat_stds)
    return thrs[0]

def train(epoch, model, trnloader, optimizer):
    model.train()
    losses, probs, preds, lbls = [], [], [], []
    for i, (inp_t, feats_t, lbl_t, hdr, filename) in tqdm(enumerate(trnloader), total=len(trnloader), mininterval=60, maxinterval=60):
        inp_t, lbl_t = inp_t.transpose(1, 0)[0].float().to(device), lbl_t.float().to(device)

        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - data_df.Age.mean()) / data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide_feats = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)

        optimizer.optimizer.zero_grad()
        out = model(inp_t, wide_feats)
        if pos_weight is not None:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t, pos_weight=pos_weight)
        elif class_weights is not None:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t, class_weights)
        else:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t)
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
    losses, probs, preds, lbls = [], [], [], []

    for i, (inp_windows_t, feats_t, lbl_t, hdr, filename) in tqdm(enumerate(valloader), total=len(valloader), mininterval=60, maxinterval=60):
        inp_windows_t, lbl_t = inp_windows_t.float().to(device), lbl_t.float().to(device)

        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - data_df.Age.mean()) / data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide_feats = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)

        outs = []
        with torch.no_grad():
            for inp_t in inp_windows_t.transpose(1, 0):
                out = model(inp_t, wide_feats)
                outs.append(out)
            out = torch.stack(outs).mean(dim=0)
        if pos_weight is not None:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t, pos_weight=pos_weight)
        elif class_weights is not None:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t, class_weights)
        else:
            loss = F.binary_cross_entropy_with_logits(out, lbl_t)

        prob = out.sigmoid().data.cpu().numpy()
        losses.append(loss.item())
        probs.append(prob)
        lbls.append(lbl_t.data.cpu().numpy())

    loss = np.mean(losses)
    lbls = np.concatenate(lbls)
    probs = np.concatenate(probs)
    auroc, auprc = compute_auc(lbls, probs)

    global patience_count, best_auroc
    patience_count += 1
    if auroc > best_auroc:
        best_auroc = auroc
        patience_count = 0
        torch.save({'epoch': epoch,
                    'arch': model.__class__.__name__,
                    'optim_state_dict': optimizer.optimizer.state_dict(),
                    'model_state_dict': model.state_dict(),
                    'best_loss': loss,
                    'best_auroc': auroc}, str(f'{results_loc}/{model_name}.tar'))
        with open(f'{results_loc}/results.csv', 'w') as f:
            f.write(f'best_epoch, loss, auroc\n')
            f.write(f'{epoch}, {loss}, {auroc}\n')

    return loss, auroc

def get_probs(model, dataloader):
    model.eval()
    probs, lbls = [], []

    for i, (inp_windows_t, feats_t, lbl_t, hdr, filename) in tqdm(enumerate(dataloader), total=len(dataloader), mininterval=60, maxinterval=60):
        inp_windows_t, lbl_t = inp_windows_t.float().to(device), lbl_t.float().to(device)

        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - data_df.Age.mean()) / data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide_feats = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)

        outs = []
        with torch.no_grad():
            for inp_t in inp_windows_t.transpose(1, 0):
                out = model(inp_t, wide_feats)
                outs.append(out)
            out = torch.stack(outs).mean(dim=0)

        probs.append(out.sigmoid().data.cpu().numpy())
        lbls.append(lbl_t.data.cpu().numpy())

    lbls = np.concatenate(lbls)
    probs = np.concatenate(probs)
    return probs, lbls

def save_predictions(model, tstloader, pred_dir):
    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    all_probs = []
    all_lbls = []
    all_filenames = []

    for i, (inp_windows_t, feats_t, lbl_t, hdr, filename) in enumerate(tstloader):
        inp_windows_t, lbl_t = inp_windows_t.float().to(device), lbl_t.float().to(device)

        _ages, _sexes = parse_demo(hdr)
        age_t = torch.FloatTensor((_ages[None].T - data_df.Age.mean()) / data_df.Age.std())
        sex_t = torch.FloatTensor(_sexes[None].T)
        wide_feats = torch.cat([age_t, sex_t, feats_t.squeeze(1).float()], dim=1).to(device)

        outs = []
        with torch.no_grad():
            for inp_t in inp_windows_t.transpose(1, 0):
                out = model(inp_t, wide_feats)
                outs.append(out)
            out = torch.stack(outs).mean(dim=0)

        probs = out.sigmoid().data.cpu().numpy()
        all_probs.append(probs)
        all_lbls.append(lbl_t.data.cpu().numpy())
        all_filenames.extend([str(f) for f in filename])

    all_probs = np.concatenate(all_probs)
    all_lbls = np.concatenate(all_lbls)

    for idx, (pid, prob, lbl) in enumerate(zip(all_filenames, all_probs, all_lbls)):
        csv_path = pred_dir / f'{Path(pid).stem}.csv'
        with open(csv_path, 'w') as f:
            f.write(f'# recording: {Path(pid).stem}\n')
            f.write(','.join(classes) + '\n')
            f.write(','.join(str(int(x)) for x in lbl) + '\n')
            f.write(','.join(f'{x:.6f}' for x in prob) + '\n')

    print(f'Saved {len(all_filenames)} prediction files to {pred_dir}')

def generate_output_files(results_loc, probs, lbls, preds, output_directory):
    out_dir = Path(output_directory)
    img_dir = out_dir / 'images'
    img_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        has_viz = True
    except ImportError:
        has_viz = False

    if has_viz:
        trn_losses = read_log_column(str(results_loc / 'log.csv'), 1)
        val_losses = read_log_column(str(results_loc / 'log.csv'), 3)
        trn_aurocs = read_log_column(str(results_loc / 'log.csv'), 2)
        val_aurocs = read_log_column(str(results_loc / 'log.csv'), 4)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        if trn_losses:
            axes[0,0].plot(trn_losses, label='Train Loss')
        if val_losses:
            axes[0,0].plot(val_losses, label='Val Loss')
        axes[0,0].set_title('Loss Curves')
        axes[0,0].legend()

        if trn_aurocs:
            axes[0,1].plot(trn_aurocs, label='Train AUROC')
        if val_aurocs:
            axes[0,1].plot(val_aurocs, label='Val AUROC')
        axes[0,1].set_title('AUROC Curves')
        axes[0,1].legend()

        cm = confusion_matrix(lbls.flatten(), preds.flatten())
        im = axes[1,0].matshow(cm, cmap='Blues')
        axes[1,0].set_title('Confusion Matrix')
        plt.colorbar(im, ax=axes[1,0])

        axes[1,1].hist(probs.flatten(), bins=50, alpha=0.7)
        axes[1,1].set_title('Prediction Distribution')
        axes[1,1].set_xlabel('Probability')

        plt.tight_layout()
        plt.savefig(img_dir / 'training_curves.png', dpi=150)
        plt.close()
        print(f'Saved training curves to {img_dir / "training_curves.png"}')
    else:
        print('matplotlib/sklearn not available, skipping images')


def read_log_column(log_path, col_idx):
    data = []
    if Path(log_path).exists():
        with open(log_path) as f:
            next(f)
            for line in f:
                parts = line.strip().split(',')
                if len(parts) > col_idx:
                    try:
                        data.append(float(parts[col_idx]))
                    except ValueError:
                        continue
    return data


def create_experiment_directory(output_directory):
    results_loc = Path(output_directory) / 'saved_models'
    results_loc.mkdir(exist_ok=True)
    results_loc = results_loc / model_name
    results_loc.mkdir(exist_ok=True)
    sw = SummaryWriter(log_dir=results_loc)
    return results_loc, sw

def create_fold_dir(results_loc, fold):
    fold_loc = results_loc / f'fold_{fold}'
    fold_loc.mkdir(exist_ok=True)
    return fold_loc

def start_log(loc, fold=None):
    name = f'log_fold_{fold}.csv' if fold is not None else 'log.csv'
    log_path = loc / name
    if not log_path.exists():
        with open(log_path, 'w') as f:
            f.write('epoch, trn_loss, trn_auroc, val_loss, val_auroc\n')

def write_log(loc, *args):
    # write_log(loc, epoch, trn_loss, trn_auroc, val_loss, val_auroc)
    # or write_log(loc, fold, epoch, trn_loss, trn_auroc, val_loss, val_auroc)
    if len(args) == 6:
        fold, epoch, trn_loss, trn_auroc, val_loss, val_auroc = args
        name = f'log_fold_{fold}.csv'
    else:
        epoch, trn_loss, trn_auroc, val_loss, val_auroc = args
        name = 'log.csv'
    with open(loc / name, 'a') as f:
        f.write(f'{epoch}, {trn_loss:.6f}, {trn_auroc:.6f}, {val_loss:.6f}, {val_auroc:.6f}\n')

def load_best_model(model_loc, model):
    # Own checkpoint (trusted source): allowlist full unpickle (PyTorch>=2.6 defaults weights_only=True)
    checkpoint = torch.load(model_loc, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_loss = checkpoint.get('best_loss', checkpoint.get('val_loss', 0.0))
    best_auroc = checkpoint.get('best_auroc', 0.0)
    print(f'Loaded best model: best_loss={best_loss:.4f}, best_auroc={best_auroc:.4f} at epoch {checkpoint["epoch"]}')
    return model
