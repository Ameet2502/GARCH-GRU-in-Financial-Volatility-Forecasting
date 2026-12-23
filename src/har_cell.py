"""
Time-Series Aggregated GARCH-GRU: a HAR (Heterogeneous Autoregressive,
Corsi 2009) extension of the paper's GARCHGRUCell (Eq. 15-20 in cells.py).

Verified against the reference deck (Mphasis/NextLabs internship project,
"Final_Presentation_GARCH_GRU", Part 3 slide 25 architecture diagram):

    eps2_lag1 = eps_{t-1}^2      eps2_sum5 = sum_{j=1..5} eps_{t-j}^2      eps2_sum20 = sum_{j=1..20} eps_{t-j}^2
    sig2_lag1 = sigma2_{t-1}     sig2_sum5 = sum_{j=1..5} sigma2_{t-j}     sig2_sum20 = sum_{j=1..20} sigma2_{t-j}

    sigma2_t = omega + gamma_d*sig2_lag1 + gamma_w*sig2_sum5 + gamma_m*sig2_sum20
                     + theta_d*eps2_lag1 + theta_w*eps2_sum5 + theta_m*eps2_sum20

i.e. gamma_{d,w,m} scale the VARIANCE-history terms and theta_{d,w,m} scale
the SQUARED-RESIDUAL (shock) terms -- the opposite pairing from a first
draft of this module, corrected after checking the reference deck's exact
equation. S_d/S_w/S_m are literal trailing rolling SUMS (not means), computed
from a 20-step history buffer the cell carries and updates internally every
step (self-contained, fully recursive/online -- matches the deck's "Raw
History (unscaled): eps_prev, sigma2_prev -- last 20 steps, recursively
updated").

Because a "20-day sum" is ~20x the magnitude of a "1-day sum" for a
stationary-ish series, the 6 gamma/theta coefficients are reparameterized as
(window-normalized fraction of total persistence) / window_length, which
keeps the recursion's effective persistence in [0, 0.999) regardless of
which horizons dominate.

DUAL-PATH INPUT (matches the deck's data-flow diagrams for both the
Embedded and Aggregated GARCH-GRU, Part 2/3 slides 17-18, 24-25): the GRU
gates consume SCALED features [log_return, cond_vol, std_resid] (min-max
scaled on train data only), while the internal GARCH/HAR recursion is
driven by the RAW (unscaled) residual eps_t = log_return_t - train_mean,
kept in a separate path. `forward()` therefore takes both `x_t_scaled` and
`eps_t_raw` explicitly, rather than assuming feature 0 of a single scaled
tensor is a valid raw residual.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


WINDOWS = {"d": 1, "w": 5, "m": 20}
HIST = 20  # length of the recursive history buffer (covers the longest, monthly, horizon)


class HARGarchParams(nn.Module):
    """Learnable omega, gamma_d, gamma_w, gamma_m, theta_d, theta_w, theta_m
    (7 conceptual parameters) via a reparameterization that guarantees
    omega>0, every coefficient>=0, and bounded total persistence."""

    def __init__(self, init_omega: float = 0.05, init_total: float = 0.9,
                 init_shares=(0.15, 0.06, 0.04, 0.55, 0.15, 0.05)):
        super().__init__()
        # order of shares: gamma_d, gamma_w, gamma_m (variance terms),
        #                  theta_d, theta_w, theta_m (shock/eps^2 terms)
        self.omega_raw = nn.Parameter(torch.tensor(math.log(math.expm1(init_omega))))
        self.total_raw = nn.Parameter(torch.logit(torch.tensor(init_total / 0.999)))
        self.shares_raw = nn.Parameter(torch.log(torch.tensor(init_shares, dtype=torch.float32)))

    def forward(self):
        omega = torch.nn.functional.softplus(self.omega_raw) + 1e-8
        total = torch.sigmoid(self.total_raw) * 0.999
        shares = torch.softmax(self.shares_raw, dim=-1)   # sums to 1, all >=0
        mass = shares * total                              # "persistence mass" per horizon
        windows = torch.tensor([WINDOWS["d"], WINDOWS["w"], WINDOWS["m"],
                                 WINDOWS["d"], WINDOWS["w"], WINDOWS["m"]],
                                dtype=mass.dtype, device=mass.device)
        coefs = mass / windows   # per-unit coefficient applied to the raw rolling SUM
        gamma_d, gamma_w, gamma_m, theta_d, theta_w, theta_m = coefs.unbind(-1)
        return omega, gamma_d, gamma_w, gamma_m, theta_d, theta_w, theta_m


def _rolling_sums(hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """hist: (B, HIST), most recent observation at index -1.
    Returns (S_d, S_w, S_m) = (1-day, 5-day, 20-day trailing rolling SUMS)."""
    s_d = hist[:, -1]
    s_w = hist[:, -5:].sum(dim=1)
    s_m = hist.sum(dim=1)
    return s_d, s_w, s_m


class HARGARCHGRUCell(nn.Module):
    """GARCH-GRU cell (Eq. 15-20 structure) with the single-lag GARCH
    recursion replaced by the 7-parameter HAR recursion above. The GRU gate
    equations and the gamma-scaled additive fusion (Eq. 16-20) are
    unchanged from GARCHGRUCell. `input_size` is the width of the SCALED
    feature vector driving the GRU gates (3 for the base model, 6 for the
    regime-aware model); the raw residual for the internal recursion is
    passed separately to forward()/init_state()."""

    def __init__(self, input_size: int, hidden_size: int, init_omega: float = 0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.garch = HARGarchParams(init_omega=init_omega)
        self.W_g = nn.Linear(1, hidden_size, bias=True)
        self.gamma = nn.Parameter(torch.tensor(0.5))

        self.W_z = nn.Linear(input_size, hidden_size, bias=False)
        self.U_z = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_r = nn.Linear(input_size, hidden_size, bias=False)
        self.U_r = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_h = nn.Linear(input_size, hidden_size, bias=False)
        self.U_h = nn.Linear(hidden_size, hidden_size, bias=True)

    def init_state(self, batch_size: int, eps_window_raw: torch.Tensor, device):
        """eps_window_raw: (B, L) the RAW (unscaled) residual sequence for
        this sample (L = the model's lookback window, e.g. 22)."""
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        seed_var = eps_window_raw.var(dim=1, unbiased=False).clamp_min(1e-8)   # (B,)

        L = eps_window_raw.shape[1]
        eps2 = eps_window_raw ** 2
        if L >= HIST:
            eps2_hist = eps2[:, -HIST:].clone()
        else:
            pad = seed_var.unsqueeze(-1).expand(batch_size, HIST - L)
            eps2_hist = torch.cat([pad, eps2], dim=1)
        # cold-start the sigma^2 history buffer at the sample variance
        # (no per-day GARCH history is observable before t=0 for this window)
        sigma2_hist = seed_var.unsqueeze(-1).expand(batch_size, HIST).clone()
        eps_prev0 = eps_window_raw[:, -1] if L > 0 else torch.zeros(batch_size, device=device)
        return h0, eps_prev0, eps2_hist, sigma2_hist

    def forward(self, x_t_scaled, eps_t_raw, h_prev, eps_prev, eps2_hist, sigma2_hist):
        omega, gamma_d, gamma_w, gamma_m, theta_d, theta_w, theta_m = self.garch()

        eps2_d, eps2_w, eps2_m = _rolling_sums(eps2_hist)
        sig2_d, sig2_w, sig2_m = _rolling_sums(sigma2_hist)

        sigma2_t = (omega
                    + gamma_d * sig2_d + gamma_w * sig2_w + gamma_m * sig2_m
                    + theta_d * eps2_d + theta_w * eps2_w + theta_m * eps2_m)

        g_pre = self.W_g(sigma2_t.unsqueeze(-1))
        z_t = torch.sigmoid(self.W_z(x_t_scaled) + self.U_z(h_prev))
        r_t = torch.sigmoid(self.W_r(x_t_scaled) + self.U_r(h_prev))
        h_tilde = torch.tanh(self.W_h(x_t_scaled) + self.U_h(r_t * h_prev))
        h_hat = (1 - z_t) * h_prev + z_t * h_tilde
        h_t = torch.tanh(h_hat + self.gamma * g_pre)

        # recursively slide the history buffers: drop oldest, append newest
        eps2_hist_new = torch.cat([eps2_hist[:, 1:], (eps_t_raw ** 2).unsqueeze(-1)], dim=1)
        sigma2_hist_new = torch.cat([sigma2_hist[:, 1:], sigma2_t.unsqueeze(-1)], dim=1)

        return h_t, eps_t_raw, eps2_hist_new, sigma2_hist_new, sigma2_t


class HARGarchGRUSeq(nn.Module):
    """Runs HARGARCHGRUCell across (B, L, input_size) SCALED features plus a
    (B, L) RAW eps_raw sequence, returning the final hidden state (for a
    VolOutputHead) plus the full sigma2 path."""

    def __init__(self, input_size: int, hidden_size: int, init_omega: float = 0.05):
        super().__init__()
        self.cell = HARGARCHGRUCell(input_size, hidden_size, init_omega=init_omega)
        self.hidden_size = hidden_size

    def forward(self, x_scaled: torch.Tensor, eps_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, F = x_scaled.shape
        device = x_scaled.device
        h, eps_prev, eps2_hist, sigma2_hist = self.cell.init_state(B, eps_raw, device)
        sigma2_path = []
        for t in range(L):
            h, eps_prev, eps2_hist, sigma2_hist, sigma2_t = self.cell(
                x_scaled[:, t, :], eps_raw[:, t], h, eps_prev, eps2_hist, sigma2_hist)
            sigma2_path.append(sigma2_t)
        return h, torch.stack(sigma2_path, dim=1)


class HARGarchGRUModel(nn.Module):
    """Full 'Time-Series Aggregated GARCH-GRU' forecasting model (Part 3 of
    the reference deck, 1 layer): HARGarchGRUSeq + the standard
    softplus/sqrt VolOutputHead."""

    def __init__(self, input_size: int = 3, hidden_size: int = 16,
                 init_omega: float = 0.05, dropout: float = 0.1):
        super().__init__()
        from .models import VolOutputHead
        self.seq = HARGarchGRUSeq(input_size, hidden_size, init_omega=init_omega)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.head = VolOutputHead(hidden_size)

    def forward(self, x_scaled, eps_raw):
        h_last, _ = self.seq(x_scaled, eps_raw)
        if self.dropout is not None:
            h_last = self.dropout(h_last)
        return self.head(h_last)
