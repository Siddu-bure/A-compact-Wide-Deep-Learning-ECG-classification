#!/usr/bin/env python
"""1-batch memory probe for the big-copy config (paper scale + LSTM + pool x20).
Runs ~2 min on 1 GPU. Prints peak CUDA MB. Go/no-go vs card memory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from model import CTN
from utils import classes

B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
torch.manual_seed(1)
device = torch.device('cuda')

model = CTN(d_model=256, nhead=8, d_ff=2048, num_layers=8, dropout_rate=0.2,
            deepfeat_sz=64, nb_feats=20, nb_demo=2, classes=classes,
            lstm_hidden=256, lstm_layers=1, downsample=20).to(device)
print(f'params: {sum(p.numel() for p in model.parameters()):,}')
model.train()
x = torch.randn(B, 12, 7500).to(device)
wide = torch.randn(B, 22).to(device)
lbl = torch.randint(0, 2, (B, len(classes))).float().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-5)
torch.cuda.reset_peak_memory_stats()
out = model(x, wide)
loss = F.binary_cross_entropy_with_logits(out, lbl)
loss.backward()
opt.step()
torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated() / 1024 ** 2
print(f'B={B} loss={loss.item():.4f} PEAK_MB={peak:.0f}')
