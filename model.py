import math

import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    "Implement the PE function."
    def __init__(self, d_model, dropout, max_len=7500):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False)
        return self.dropout(x)

class Transformer(nn.Module):
    '''
    Transformer encoder processes LSTM-processed ECG samples
    Stacks a number of TransformerEncoderLayers
    '''
    def __init__(self, d_model, h, d_ff, num_layers, dropout):
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.h = h
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.dropout = dropout
        self.pe = PositionalEncoding(d_model, dropout=0.1)

        encode_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.h,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encode_layer, self.num_layers)

    def forward(self, x):
        out = self.pe(x)
        out = self.transformer_encoder(out)
        out = out.mean(dim=1)
        return out

def _weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

class CTN(nn.Module):
    def __init__(self, d_model, nhead, d_ff, num_layers, dropout_rate, deepfeat_sz, nb_feats, nb_demo, classes, lstm_hidden=16, lstm_layers=1, downsample=1):
        super(CTN, self).__init__()

        # Paper-faithful ~20x downsampling WITHOUT convolutions (plain average-pool).
        # Table 2 of the paper downsamples 7500 -> ~375 steps via 6 conv layers;
        # we keep the factor but use parameter-free pooling, then NN+LSTM+Transformer.
        self.downsample = downsample
        if downsample > 1:
            self.down_pool = nn.AvgPool1d(kernel_size=downsample, stride=downsample)

        self.input_proj = nn.Linear(12, d_model)

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0.0
        )
        self.lstm_proj = nn.Linear(lstm_hidden, d_model)

        self.transformer = Transformer(d_model, nhead, d_ff, num_layers, dropout=0.1)
        self.fc1 = nn.Linear(d_model, deepfeat_sz)
        self.fc2 = nn.Linear(deepfeat_sz + nb_feats + nb_demo, len(classes))
        self.dropout = nn.Dropout(dropout_rate)

        self.apply(_weights_init)

    def forward(self, x, wide_feats):
        # x: (batch, 12, 7500)
        if self.downsample > 1:
            x = self.down_pool(x)             # (batch, 12, 7500/downsample), e.g. 375
        x = x.permute(0, 2, 1)           # (batch, seq, 12)
        x = self.input_proj(x)            # (batch, seq, d_model)
        lstm_out, _ = self.lstm(x)        # (batch, seq, lstm_hidden)
        proj_out = self.lstm_proj(lstm_out)  # (batch, seq, d_model)
        out = self.transformer(proj_out)  # (batch, d_model)
        out = self.dropout(F.relu(self.fc1(out)))
        out = self.fc2(torch.cat([wide_feats, out], dim=1))
        return out