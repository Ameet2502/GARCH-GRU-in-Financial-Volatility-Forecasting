"""
Custom recurrent cells implementing the paper's equations exactly.

  ManualGRUCell / ManualLSTMCell   -- hand-rolled standard cells (Eq. 4-13),
                                       used only to validate the custom-cell
                                       implementation methodology against
                                       torch.nn.GRUCell / torch.nn.LSTMCell
                                       (paper's Table 2 paired t-test).

  GARCHGRUCell   -- integrated GARCH-GRU cell (Eq. 15-20).
  GARCHLSTMCell  -- integrated GARCH-LSTM cell (Eq. 21-28).
  EmbeddedGARCHOutputGateLSTMCell -- 'bl_GARCH_LSTM' benchmark: replaces the
                                     LSTM output gate with a deterministic
                                     function of the GARCH conditional
                                     variance (Zhao et al. 2024 style).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# Plain, hand-rolled cells (for validating custom-cell correctness, Table 2)
# --------------------------------------------------------------------------
class ManualGRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.W_z = nn.Linear(input_size, hidden_size, bias=False)
        self.U_z = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_r = nn.Linear(input_size, hidden_size, bias=False)
        self.U_r = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_h = nn.Linear(input_size, hidden_size, bias=False)
        self.U_h = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x_t, h_prev):
        z_t = torch.sigmoid(self.W_z(x_t) + self.U_z(h_prev))
        r_t = torch.sigmoid(self.W_r(x_t) + self.U_r(h_prev))
        h_tilde = torch.tanh(self.W_h(x_t) + self.U_h(r_t * h_prev))
        h_t = (1 - z_t) * h_prev + z_t * h_tilde
        return h_t

    @torch.no_grad()
    def load_from_torch_grucell(self, cell: nn.GRUCell):
        # torch.nn.GRUCell packs [reset, update, new] gates in that order, and
        # uses the convention h' = (1-z)*n + z*h_prev, i.e. z gates *retention*
        # of the old state. The paper's Eq.13 uses the opposite (original
        # Cho/Chung 2014) labeling h_t = (1-z_t)*h_prev + z_t*h_tilde, i.e. z
        # gates the *write* of the new candidate. The two are the same GRU up
        # to relabeling z <-> 1-z, so we negate the update-gate weights/bias
        # (sigmoid(-a) = 1-sigmoid(a)) to make the two implementations
        # numerically identical for a paired-output equivalence test.
        H = self.hidden_size
        Wi, Wh = cell.weight_ih, cell.weight_hh
        bi, bh = cell.bias_ih, cell.bias_hh
        r_i, z_i, n_i = Wi[0:H], Wi[H:2 * H], Wi[2 * H:3 * H]
        r_h, z_h, n_h = Wh[0:H], Wh[H:2 * H], Wh[2 * H:3 * H]
        br_i, bz_i, bn_i = bi[0:H], bi[H:2 * H], bi[2 * H:3 * H]
        br_h, bz_h, bn_h = bh[0:H], bh[H:2 * H], bh[2 * H:3 * H]
        self.W_r.weight.copy_(r_i); self.U_r.weight.copy_(r_h)
        self.U_r.bias.copy_(br_i + br_h)
        self.W_z.weight.copy_(-z_i); self.U_z.weight.copy_(-z_h)
        self.U_z.bias.copy_(-(bz_i + bz_h))
        self.W_h.weight.copy_(n_i); self.U_h.weight.copy_(n_h)
        # torch.nn.GRUCell keeps separate input-branch and hidden-branch
        # biases for the candidate gate (because the reset gate multiplies
        # only the hidden branch): n = tanh(W_in x + b_in + r*(W_hn h + b_hn)).
        # Store both and add them explicitly in forward_matching_torch.
        self.register_buffer("_bn_i", bn_i.clone())
        self.register_buffer("_bn_h", bn_h.clone())
        self.U_h.bias.zero_()

    def forward_matching_torch(self, x_t, h_prev):
        # identical math to torch.nn.GRUCell (bias split n_i vs n_h)
        z_t = torch.sigmoid(self.W_z(x_t) + self.U_z(h_prev))
        r_t = torch.sigmoid(self.W_r(x_t) + self.U_r(h_prev))
        n_i = self.W_h(x_t) + self._bn_i
        n_h = torch.nn.functional.linear(h_prev, self.U_h.weight, self._bn_h)
        h_tilde = torch.tanh(n_i + r_t * n_h)
        h_t = (1 - z_t) * h_prev + z_t * h_tilde
        return h_t


class ManualLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_f = nn.Linear(input_size, hidden_size, bias=False)
        self.U_f = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_i = nn.Linear(input_size, hidden_size, bias=False)
        self.U_i = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_o = nn.Linear(input_size, hidden_size, bias=False)
        self.U_o = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_c = nn.Linear(input_size, hidden_size, bias=False)
        self.U_c = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x_t, state):
        h_prev, c_prev = state
        f_t = torch.sigmoid(self.W_f(x_t) + self.U_f(h_prev))
        i_t = torch.sigmoid(self.W_i(x_t) + self.U_i(h_prev))
        o_t = torch.sigmoid(self.W_o(x_t) + self.U_o(h_prev))
        c_tilde = torch.tanh(self.W_c(x_t) + self.U_c(h_prev))
        c_t = f_t * c_prev + i_t * c_tilde
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t

    @torch.no_grad()
    def load_from_torch_lstmcell(self, cell: nn.LSTMCell):
        H = self.hidden_size
        Wi, Wh = cell.weight_ih, cell.weight_hh
        bi, bh = cell.bias_ih, cell.bias_hh
        # torch order: i, f, g(cell), o
        i_i, f_i, g_i, o_i = Wi[0:H], Wi[H:2*H], Wi[2*H:3*H], Wi[3*H:4*H]
        i_h, f_h, g_h, o_h = Wh[0:H], Wh[H:2*H], Wh[2*H:3*H], Wh[3*H:4*H]
        bi_i, bf_i, bg_i, bo_i = bi[0:H], bi[H:2*H], bi[2*H:3*H], bi[3*H:4*H]
        bi_h, bf_h, bg_h, bo_h = bh[0:H], bh[H:2*H], bh[2*H:3*H], bh[3*H:4*H]
        self.W_i.weight.copy_(i_i); self.U_i.weight.copy_(i_h); self.U_i.bias.copy_(bi_i + bi_h)
        self.W_f.weight.copy_(f_i); self.U_f.weight.copy_(f_h); self.U_f.bias.copy_(bf_i + bf_h)
        self.W_c.weight.copy_(g_i); self.U_c.weight.copy_(g_h); self.U_c.bias.copy_(bg_i + bg_h)
        self.W_o.weight.copy_(o_i); self.U_o.weight.copy_(o_h); self.U_o.bias.copy_(bo_i + bo_h)


# --------------------------------------------------------------------------
# GARCH parameter reparameterization shared by the hybrid cells
# --------------------------------------------------------------------------
class GarchParams(nn.Module):
    """Learnable (omega0, alpha, beta[, gamma_lev]) with a reparameterization
    that enforces omega0>0, alpha>=0, beta>=0, alpha+beta<1 (paper's
    'reparameterization to enforce the stationarity constraints')."""

    def __init__(self, init_alpha=0.1, init_beta=0.85, init_omega=0.05):
        super().__init__()
        self.omega_raw = nn.Parameter(torch.tensor(math.log(math.expm1(init_omega))))
        # alpha = sigmoid(a_raw) * 0.999 ; beta = sigmoid(b_raw) * (0.999 - alpha)
        self.alpha_raw = nn.Parameter(torch.logit(torch.tensor(init_alpha / 0.999)))
        beta_cap = max(0.999 - init_alpha, 1e-3)
        self.beta_raw = nn.Parameter(torch.logit(torch.tensor(min(init_beta / beta_cap, 0.999))))

    def forward(self):
        omega = torch.nn.functional.softplus(self.omega_raw) + 1e-8
        alpha = torch.sigmoid(self.alpha_raw) * 0.999
        beta = torch.sigmoid(self.beta_raw) * (0.999 - alpha)
        return omega, alpha, beta


# --------------------------------------------------------------------------
# Integrated GARCH-GRU cell (Eq. 15-20)
# --------------------------------------------------------------------------
class GARCHGRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int,
                 init_alpha=0.1, init_beta=0.85, init_omega=0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.garch = GarchParams(init_alpha, init_beta, init_omega)
        self.W_g = nn.Linear(1, hidden_size, bias=True)   # phi(.) projection, Eq.15
        self.gamma = nn.Parameter(torch.tensor(0.5))       # Eq.20 scaling

        self.W_z = nn.Linear(input_size, hidden_size, bias=False)
        self.U_z = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_r = nn.Linear(input_size, hidden_size, bias=False)
        self.U_r = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_h = nn.Linear(input_size, hidden_size, bias=False)
        self.U_h = nn.Linear(hidden_size, hidden_size, bias=True)

    def init_state(self, batch_size, eps_window, device):
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        sigma2_0 = eps_window.var(dim=1, unbiased=False).clamp_min(1e-8)  # (B,)
        eps_prev0 = torch.zeros(batch_size, device=device)
        return h0, eps_prev0, sigma2_0

    def forward(self, x_t, h_prev, eps_prev, sigma2_prev):
        omega, alpha, beta = self.garch()
        sigma2_t = omega + alpha * eps_prev ** 2 + beta * sigma2_prev  # Eq.14, using lag-1
        g_pre = self.W_g(sigma2_t.unsqueeze(-1))                       # phi(.), Eq.15
        z_t = torch.sigmoid(self.W_z(x_t) + self.U_z(h_prev))          # Eq.16
        r_t = torch.sigmoid(self.W_r(x_t) + self.U_r(h_prev))          # Eq.17
        h_tilde = torch.tanh(self.W_h(x_t) + self.U_h(r_t * h_prev))   # Eq.18
        h_hat = (1 - z_t) * h_prev + z_t * h_tilde                     # Eq.19
        h_t = torch.tanh(h_hat + self.gamma * g_pre)                   # Eq.20
        eps_t = x_t.squeeze(-1) if x_t.dim() == 2 and x_t.shape[-1] == 1 else x_t[..., 0]
        return h_t, eps_t, sigma2_t


# --------------------------------------------------------------------------
# Integrated GARCH-LSTM cell (Eq. 21-28) -- comparator architecture
# --------------------------------------------------------------------------
class GARCHLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int,
                 init_alpha=0.1, init_beta=0.85, init_omega=0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.garch = GarchParams(init_alpha, init_beta, init_omega)
        self.w = nn.Parameter(torch.tensor(0.5))  # Eq.28 coupling parameter

        self.W_f = nn.Linear(input_size, hidden_size, bias=False)
        self.U_f = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_i = nn.Linear(input_size, hidden_size, bias=False)
        self.U_i = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_o = nn.Linear(input_size, hidden_size, bias=False)
        self.U_o = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_c = nn.Linear(input_size, hidden_size, bias=False)
        self.U_c = nn.Linear(hidden_size, hidden_size, bias=True)

    def init_state(self, batch_size, eps_window, device):
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)
        sigma2_0 = eps_window.var(dim=1, unbiased=False).clamp_min(1e-8)
        eps_prev0 = torch.zeros(batch_size, device=device)
        return h0, c0, eps_prev0, sigma2_0

    def forward(self, x_t, state):
        h_prev, c_prev, eps_prev, sigma2_prev = state
        omega, alpha, beta = self.garch()
        g_t = omega + alpha * eps_prev ** 2 + beta * sigma2_prev  # Eq.21 (scalar per batch elem)

        f_t = torch.sigmoid(self.W_f(x_t) + self.U_f(h_prev))     # Eq.22
        i_t = torch.sigmoid(self.W_i(x_t) + self.U_i(h_prev))     # Eq.23
        o_t = torch.sigmoid(self.W_o(x_t) + self.U_o(h_prev))     # Eq.24
        c_tilde = torch.tanh(self.W_c(x_t) + self.U_c(h_prev))    # Eq.25
        c_t = f_t * c_prev + i_t * c_tilde                        # Eq.26
        h_tilde = o_t * torch.tanh(c_t)                           # Eq.27
        h_t = (1 + self.w * torch.tanh(g_t)).unsqueeze(-1) * h_tilde  # Eq.28

        eps_t = x_t.squeeze(-1) if x_t.dim() == 2 and x_t.shape[-1] == 1 else x_t[..., 0]
        return h_t, c_t, eps_t, g_t


# --------------------------------------------------------------------------
# 'bl_GARCH_LSTM' benchmark: embedded hybrid replacing the LSTM output gate
# with a GARCH-driven scalar (Zhao et al. 2024 style; scalar hidden-state /
# zero-mean-innovation limitations as critiqued in the paper).
# --------------------------------------------------------------------------
class EmbeddedGARCHOutputGateLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int,
                 init_alpha=0.1, init_beta=0.85, init_omega=0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.garch = GarchParams(init_alpha, init_beta, init_omega)
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))

        self.W_f = nn.Linear(input_size, hidden_size, bias=False)
        self.U_f = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_i = nn.Linear(input_size, hidden_size, bias=False)
        self.U_i = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_c = nn.Linear(input_size, hidden_size, bias=False)
        self.U_c = nn.Linear(hidden_size, hidden_size, bias=True)

    def init_state(self, batch_size, eps_window, device):
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)
        sigma2_0 = eps_window.var(dim=1, unbiased=False).clamp_min(1e-8)
        eps_prev0 = torch.zeros(batch_size, device=device)
        return h0, c0, eps_prev0, sigma2_0

    def forward(self, x_t, state):
        h_prev, c_prev, eps_prev, sigma2_prev = state
        omega, alpha, beta = self.garch()
        sigma2_t = omega + alpha * eps_prev ** 2 + beta * sigma2_prev

        f_t = torch.sigmoid(self.W_f(x_t) + self.U_f(h_prev))
        i_t = torch.sigmoid(self.W_i(x_t) + self.U_i(h_prev))
        c_tilde = torch.tanh(self.W_c(x_t) + self.U_c(h_prev))
        c_t = f_t * c_prev + i_t * c_tilde
        # output gate replaced by a deterministic (scalar, per-batch, not
        # per-hidden-unit) function of GARCH variance -> "scalar hidden
        # state" limitation reproduced faithfully.
        o_t = torch.sigmoid(self.a * sigma2_t + self.b).unsqueeze(-1)
        h_t = o_t * torch.tanh(c_t)

        eps_t = x_t.squeeze(-1) if x_t.dim() == 2 and x_t.shape[-1] == 1 else x_t[..., 0]
        return h_t, c_t, eps_t, sigma2_t
