"""
Full sequence-to-one volatility-forecasting models built on top of cells.py.

All models consume a window of shape (B, L, F) where F=1 is eps_t (or F=2
for the pipeline hybrids, which append a classical-GARCH conditional std as
an extra channel) and output a single non-negative volatility forecast per
sequence, via the paper's "softplus activation followed by square-root
transformation" output head.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

from .cells import (GARCHGRUCell, GARCHLSTMCell, EmbeddedGARCHOutputGateLSTMCell,
                     ManualGRUCell, ManualLSTMCell)


class VolOutputHead(nn.Module):
    """Linear -> softplus -> sqrt : guarantees a non-negative volatility."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, h):
        raw = self.fc(h).squeeze(-1)
        var = torch.nn.functional.softplus(raw) + 1e-8
        return torch.sqrt(var)


def _stack_dropout(h, dropout: nn.Dropout | None):
    return dropout(h) if dropout is not None else h


class GarchGRUModel(nn.Module):
    """Integrated GARCH-GRU with optional stacked layers (paper: 'hierarchical
    feature fusion through stacked integrated layers')."""

    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GARCHGRUCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x):
        # x: (B, L, F); only column 0 (eps) drives the GARCH recursion
        B, L, F = x.shape
        eps_window = x[..., 0]
        layer_in = x
        h_last = None
        for li, cell in enumerate(self.layers):
            h, eps_prev, sigma2_prev = cell.init_state(B, eps_window, x.device)
            outs = []
            for t in range(L):
                x_t = layer_in[:, t, :]
                h, eps_prev, sigma2_prev = cell(x_t, h, eps_prev, sigma2_prev)
                outs.append(h)
            seq_out = torch.stack(outs, dim=1)  # (B, L, H)
            seq_out = _stack_dropout(seq_out, self.dropout)
            layer_in = seq_out
            h_last = h
        return self.head(h_last)


class GarchLSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GARCHLSTMCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x):
        B, L, F = x.shape
        eps_window = x[..., 0]
        layer_in = x
        h_last = None
        for li, cell in enumerate(self.layers):
            h, c, eps_prev, g_prev = cell.init_state(B, eps_window, x.device)
            outs = []
            for t in range(L):
                x_t = layer_in[:, t, :]
                h, c, eps_prev, g_prev = cell(x_t, (h, c, eps_prev, g_prev))
                outs.append(h)
            seq_out = torch.stack(outs, dim=1)
            seq_out = _stack_dropout(seq_out, self.dropout)
            layer_in = seq_out
            h_last = h
        return self.head(h_last)


class EmbeddedGARCHLSTMModel(nn.Module):
    """bl_GARCH_LSTM benchmark (Zhao et al. 2024 style)."""

    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EmbeddedGARCHOutputGateLSTMCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x):
        B, L, F = x.shape
        eps_window = x[..., 0]
        layer_in = x
        h_last = None
        for li, cell in enumerate(self.layers):
            h, c, eps_prev, sigma2_prev = cell.init_state(B, eps_window, x.device)
            outs = []
            for t in range(L):
                x_t = layer_in[:, t, :]
                h, c, eps_prev, sigma2_prev = cell(x_t, (h, c, eps_prev, sigma2_prev))
                outs.append(h)
            seq_out = torch.stack(outs, dim=1)
            seq_out = _stack_dropout(seq_out, self.dropout)
            layer_in = seq_out
            h_last = h
        return self.head(h_last)


class PlainGRUModel(nn.Module):
    """Standard GRU (also used, with input_size=2, as the pl_GARCH_GRU
    pipeline hybrid when fed [eps_t, garch_sigma_t])."""

    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                           batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x):
        out, h_n = self.gru(x)
        h_last = out[:, -1, :]
        h_last = _stack_dropout(h_last, self.dropout)
        return self.head(h_last)


class PlainLSTMModel(nn.Module):
    """Standard LSTM (also used, with input_size=2, as pl_GARCH_LSTM)."""

    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                             batch_first=True,
                             dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        h_last = out[:, -1, :]
        h_last = _stack_dropout(h_last, self.dropout)
        return self.head(h_last)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerVolModel(nn.Module):
    def __init__(self, input_size=1, d_model=16, nhead=2, num_layers=1,
                 dropout=0.1, dim_feedforward=32):
        super().__init__()
        self.proj = nn.Linear(input_size, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                dim_feedforward=dim_feedforward,
                                                dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = VolOutputHead(d_model)

    def forward(self, x):
        z = self.proj(x)
        z = self.pos(z)
        out = self.encoder(z)
        h_last = out[:, -1, :]
        return self.head(h_last)


# --------------------------------------------------------------------------
# Manual-cell wrappers used only for the Table-2-style validation test
# --------------------------------------------------------------------------
class ManualGRUSeq(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = ManualGRUCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x):
        B, L, F = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        for t in range(L):
            h = self.cell(x[:, t, :], h)
        return h


class ManualLSTMSeq(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = ManualLSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x):
        B, L, F = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)
        for t in range(L):
            h, c = self.cell(x[:, t, :], (h, c))
        return h


MODEL_REGISTRY = {
    "eh_GARCH_GRU": lambda hp: GarchGRUModel(1, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "eh_GARCH_LSTM": lambda hp: GarchLSTMModel(1, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "bl_GARCH_LSTM": lambda hp: EmbeddedGARCHLSTMModel(1, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "pl_GARCH_GRU": lambda hp: PlainGRUModel(2, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "pl_GARCH_LSTM": lambda hp: PlainLSTMModel(2, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "GRU": lambda hp: PlainGRUModel(1, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "LSTM": lambda hp: PlainLSTMModel(1, hp["hidden_size"], hp["num_layers"], hp["dropout"]),
    "Transformer": lambda hp: TransformerVolModel(1, hp["hidden_size"], hp.get("nhead", 2),
                                                   hp["num_layers"], hp["dropout"]),
}

PIPELINE_MODELS = {"pl_GARCH_GRU", "pl_GARCH_LSTM"}
