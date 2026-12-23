"""
Regime-Aware (Time-Series Aggregated) Multi-Task GARCH-GRU.

Verified against the reference deck (Part 7, slides 47-50):
  - Input: 6 SCALED features per timestep -- [log_return, cond_vol,
    std_resid] (the same 3 "direct sequence features" as the base Aggregated
    GARCH-GRU, Part 3) plus the 3 live causal HMM forward-filtered regime
    probabilities. The raw (unscaled) residual eps_t = log_return_t -
    train_mean drives the internal HAR-GARCH recursion separately (dual-path
    design, same as har_cell.py).
  - Architecture: "AggregatedGARCHGRUCellExact -- Layer 1 -> Dropout ->
    Layer 2" -- two stacked HAR-GARCH-GRU cells (the original single-cell
    version is Part 3's non-regime-aware model). Layer 2 receives layer 1's
    hidden-state sequence as its scaled input (matching this codebase's
    existing stacking convention for the paper's own multi-layer GarchGRUModel,
    src/models.py); both layers' internal HAR/GARCH recursions are driven by
    the SAME real eps_raw history (each layer keeps an independent set of
    HAR-GARCH parameters, but there is only one physical residual series).
  - Two heads share the final layer's hidden state: fc_vol (softplus->sqrt)
    and fc_regime (3-class logits).
  - Loss = MSE(vol) + lambda_aux * CE(regime), lambda_aux = 0.001. The deck's
    Cell 5 builds "y_regime:[N,3] soft labels" -- i.e. the classification
    target is the HMM's own soft probability vector (not a hard argmax
    label), so CE here is the standard soft-target cross-entropy
    -mean(sum(target_probs * log_softmax(logits), dim=-1)).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .har_cell import HARGARCHGRUCell
from .models import VolOutputHead

N_REGIMES = 3
DEFAULT_LAMBDA_AUX = 0.001


class RegimeAwareMultiTaskGARCHGRU(nn.Module):
    def __init__(self, input_size: int = 6, hidden_size: int = 16,
                 init_omega: float = 0.05, dropout: float = 0.1, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            HARGARCHGRUCell(input_size if i == 0 else hidden_size, hidden_size, init_omega=init_omega)
            for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.vol_head = VolOutputHead(hidden_size)
        self.regime_head = nn.Linear(hidden_size, N_REGIMES)

    def forward(self, x_scaled: torch.Tensor, eps_raw: torch.Tensor):
        """x_scaled: (B, L, input_size) scaled features (feature composition
        documented in the module docstring). eps_raw: (B, L) the raw
        (unscaled) residual driving every layer's internal HAR recursion.
        Returns (vol_hat: (B,), regime_logits: (B, 3))."""
        B, L, F = x_scaled.shape
        device = x_scaled.device
        layer_in = x_scaled
        h_final = None
        for li, cell in enumerate(self.layers):
            h, eps_prev, eps2_hist, sigma2_hist = cell.init_state(B, eps_raw, device)
            outs = []
            for t in range(L):
                h, eps_prev, eps2_hist, sigma2_hist, _ = cell(
                    layer_in[:, t, :], eps_raw[:, t], h, eps_prev, eps2_hist, sigma2_hist)
                outs.append(h)
            seq_out = torch.stack(outs, dim=1)
            if self.dropout is not None and li < self.num_layers - 1:
                seq_out = self.dropout(seq_out)   # "Layer 1 -> Dropout -> Layer 2"
            layer_in = seq_out
            h_final = h
        if self.dropout is not None:
            h_final = self.dropout(h_final)
        vol_hat = self.vol_head(h_final)
        regime_logits = self.regime_head(h_final)
        return vol_hat, regime_logits


def multitask_loss(vol_hat: torch.Tensor, vol_target: torch.Tensor,
                    regime_logits: torch.Tensor, regime_target_probs: torch.Tensor,
                    lambda_aux: float = DEFAULT_LAMBDA_AUX) -> tuple[torch.Tensor, dict]:
    """loss = MSE(vol) + lambda_aux * CE(regime).
    `regime_target_probs` is a (B, 3) SOFT label (the HMM's own probability
    vector), matching the deck's "y_regime:[N,3] soft labels" -- so CE is
    computed as the standard soft-target cross-entropy rather than
    F.cross_entropy's usual hard-index form.
    Returns (total_loss, {'mse': ..., 'ce': ..., 'total': ...}) for logging."""
    mse = torch.nn.functional.mse_loss(vol_hat, vol_target)
    log_probs = torch.nn.functional.log_softmax(regime_logits, dim=-1)
    ce = -(regime_target_probs * log_probs).sum(dim=-1).mean()
    total = mse + lambda_aux * ce
    return total, {"mse": float(mse.detach()), "ce": float(ce.detach()), "total": float(total.detach())}
