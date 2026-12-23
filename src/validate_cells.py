"""Reproduces the paper's Table 2: paired t-test comparing outputs of the
custom (hand-rolled) GRU/LSTM cell implementations against PyTorch's
built-in nn.GRUCell / nn.LSTMCell, on identical weights and random inputs.
This validates that any performance differences later attributed to the
GARCH-GRU/LSTM integration are not implementation artifacts."""
import torch
import numpy as np
from scipy import stats
from .cells import ManualGRUCell, ManualLSTMCell


def validate(hidden_size=16, input_size=1, n_samples=500, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    results = {}

    # ---- GRU ----
    ref = torch.nn.GRUCell(input_size, hidden_size)
    custom = ManualGRUCell(input_size, hidden_size)
    custom.load_from_torch_grucell(ref)
    x = torch.randn(n_samples, input_size)
    h0 = torch.randn(n_samples, hidden_size)
    with torch.no_grad():
        y_ref = ref(x, h0)
        y_custom = custom.forward_matching_torch(x, h0)
    diff = (y_custom - y_ref).flatten().numpy()
    t, p = stats.ttest_1samp(diff, 0.0)
    results["GRU"] = dict(mean_diff=float(diff.mean()), t=float(t), p=float(p),
                           max_abs_diff=float(np.abs(diff).max()))

    # ---- LSTM ----
    ref_l = torch.nn.LSTMCell(input_size, hidden_size)
    custom_l = ManualLSTMCell(input_size, hidden_size)
    custom_l.load_from_torch_lstmcell(ref_l)
    x = torch.randn(n_samples, input_size)
    h0 = torch.randn(n_samples, hidden_size)
    c0 = torch.randn(n_samples, hidden_size)
    with torch.no_grad():
        h_ref, c_ref = ref_l(x, (h0, c0))
        h_custom, c_custom = custom_l(x, (h0, c0))
    diff = (h_custom - h_ref).flatten().numpy()
    t, p = stats.ttest_1samp(diff, 0.0)
    results["LSTM"] = dict(mean_diff=float(diff.mean()), t=float(t), p=float(p),
                            max_abs_diff=float(np.abs(diff).max()))

    return results


if __name__ == "__main__":
    r = validate()
    for k, v in r.items():
        print(f"{k}: mean_diff={v['mean_diff']:.6g} t={v['t']:.4f} p={v['p']:.4f} "
              f"max_abs_diff={v['max_abs_diff']:.2e}")
