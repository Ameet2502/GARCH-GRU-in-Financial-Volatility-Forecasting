"""Training / evaluation engine: builds sliding-window datasets, trains a
model with Adam + early stopping (patience 10, monitoring validation MSE,
paper Sec. 4.1 'Model Configuration'), and reports test-set MSE/MAE."""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn

from .data_utils import Dataset, make_windows, split_windows
from .garch import fit_garch
from .models import MODEL_REGISTRY, PIPELINE_MODELS

DEFAULT_HP = dict(hidden_size=16, num_layers=1, dropout=0.1, lr=2e-2,
                   batch_size=128, max_epochs=60, patience=6, weight_decay=0.0)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _make_loader(X, y, batch_size, shuffle):
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def prepare_windows_for_model(ds: Dataset, model_name: str, window: int, horizon: int,
                               test_days: int = 252):
    """Returns train/val/test Windows, plus (for pipeline models) the fitted
    classical GARCH object used to build the extra input channel."""
    garch_fit = None
    extra_feature = None
    if model_name in PIPELINE_MODELS:
        n_test = min(test_days, len(ds.eps) // 3)
        pre_test_eps = ds.eps[: len(ds.eps) - n_test]
        garch_fit = fit_garch(pre_test_eps, gjr=False)
        sigma2_full = garch_fit.forecast_path(ds.eps, start_idx=0)
        extra_feature = np.sqrt(np.clip(sigma2_full, 1e-12, None)).astype(np.float32)

    windows = make_windows(ds, window=window, horizon=horizon, extra_feature=extra_feature)
    train_w, val_w, test_w = split_windows(windows, test_days=test_days)
    return train_w, val_w, test_w, garch_fit


def train_one(model_name: str, ds: Dataset, window: int, horizon: int, hp: dict,
              seed: int = 0, device: str = "cpu", verbose: bool = False):
    set_seed(seed)
    train_w, val_w, test_w = prepare_windows_for_model(ds, model_name, window, horizon)[:3]

    model = MODEL_REGISTRY[model_name](hp).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay", 0.0))
    loss_fn = nn.MSELoss()

    train_loader = _make_loader(train_w.X, train_w.y, hp["batch_size"], shuffle=True)

    Xval = torch.from_numpy(val_w.X).to(device)
    yval = torch.from_numpy(val_w.y).to(device)
    Xtest = torch.from_numpy(test_w.X).to(device)
    ytest = torch.from_numpy(test_w.y).to(device)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_ctr = 0

    for epoch in range(hp["max_epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xval)
            val_loss = loss_fn(val_pred, yval).item()

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= hp["patience"]:
                if verbose:
                    print(f"  early stop at epoch {epoch}, best_val={best_val:.6f}")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(Xtest).cpu().numpy()
    y_true = test_w.y
    mse = float(np.mean((test_pred - y_true) ** 2))
    mae = float(np.mean(np.abs(test_pred - y_true)))
    return dict(mse=mse, mae=mae, n_test=len(y_true), model=model,
                test_pred=test_pred, test_true=y_true, test_dates=test_w.target_dates)


def eval_classical_garch(ds: Dataset, horizon: int, gjr: bool, window: int = 22,
                          test_days: int = 252):
    """Evaluate a classical GARCH(1,1) / GJR-GARCH(1,1,1) on the *same* set of
    target dates used by the neural models (built via make_windows with no
    extra feature, so the target-date alignment matches exactly)."""
    windows = make_windows(ds, window=window, horizon=horizon, extra_feature=None)
    _, _, test_w = split_windows(windows, test_days=test_days)

    n_test = min(test_days, len(ds.eps) // 3)
    pre_test_eps = ds.eps[: len(ds.eps) - n_test]
    fit = fit_garch(pre_test_eps, gjr=gjr)

    sigma2_full = fit.forecast_path(ds.eps, start_idx=0)  # one-step-ahead, full series
    date_to_idx = {d: i for i, d in enumerate(ds.dates)}

    preds = []
    for end_date, tgt_date in zip(test_w.end_dates, test_w.target_dates):
        end_i = date_to_idx[end_date]
        sigma2_one_step = sigma2_full[end_i + 1] if (end_i + 1) < len(sigma2_full) else sigma2_full[-1]
        sigma2_h = fit.forecast_h_step(sigma2_one_step, horizon)
        preds.append(np.sqrt(max(sigma2_h, 1e-12)))
    preds = np.asarray(preds, dtype=np.float32)
    y_true = test_w.y
    mse = float(np.mean((preds - y_true) ** 2))
    mae = float(np.mean(np.abs(preds - y_true)))
    return dict(mse=mse, mae=mae, n_test=len(y_true), fit=fit,
                test_pred=preds, test_true=y_true, test_dates=test_w.target_dates)
