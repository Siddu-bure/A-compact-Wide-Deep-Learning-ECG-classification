output/big_11m — NN+LSTM+Transformer FULL-WIDTH results (3 folds + ensembles)
===============================================================================
Config : d=256, H=256, 8 layers, 8 heads, d_ff=2048, poolx20, batch 32 (ECG_BIG=1)
Params : 11,134,829 per fold-model (3 x 11.1M = ~33M ensemble)
Train  : A100-SXM4-40GB, dgx/gpu1, job 437835, 6.6 h total (fold3: 49 ep, fold4: 16, fold6: 19)

INPUTS NEEDED (HPC paths, not stored here):
  unified_data/            8,763 .hea/.mat pairs (Q1960.mat missing -> filtered)
  records_filtered.csv     patient rows + labels + fold column
  feats/*/all_feats_ch_1.zip  precomputed wide-feature tables

OUTPUTS PRODUCED (this folder):
  ctn/fold_{3,4,6}/ctn.tar          (removed Nov 2026 to save space; scores below are frozen)
  ctn/fold_{3,4,6}/log_fold_{N}.csv epoch loss/AUROC curves
  ctn/fold_{3,4,6}/results.csv      best-epoch record
  ctn/fold_{3,4,6}/thrs.txt         per-model thresholds
  ctn/fold_{3,4,6}/feat_means.txt, feat_stds.txt
  ctn/fold_{3,4,6}/val_{V}/tst_{T}_results.csv  per-fold scores
  ctn/fold_{3,4,6}/predictions/*.csv  per-patient test predictions
  ensemble_results.csv       OR-vote ensemble: challenge 0.4636
  ensemble_mean_results.csv  mean + tuned thresholds: challenge 0.5269
  ensemble_fine_results.csv  mean + fine thresholds: challenge 0.5639 (best)
  ensemble_*_thrs.txt        tuned threshold vectors

SCORES: folds 0.450 / 0.432 / 0.495 | OR 0.464 | mean 0.527 | fine 0.564 (paper: 0.533)
