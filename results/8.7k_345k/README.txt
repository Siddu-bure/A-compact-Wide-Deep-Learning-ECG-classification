345k_4layers -- NN+LSTM+Transformer, single model (unified 80/10/10 split)
params: 345,709 | d_model=64, 4 layers, 4 heads, d_ff=512, LSTM-16, full 7500 steps
train: job 429359 (A30 slice, fat/cn25) | eval: jobs 430369/431080 (fat/cn22)
VAL challenge=0.5069 | TEST challenge=0.5377 (paper team test: 0.533)
contents: checkpoint + logs + thresholds + results + 877 prediction CSVs + training_curves.png
