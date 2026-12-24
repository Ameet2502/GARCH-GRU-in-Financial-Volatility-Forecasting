"""The trained networks in plain NumPy, for serving.

PyTorch is needed to train but not to forecast: a forecast is a few hundred
matrix products. Leaving it out cuts the service from about 640 MB of memory
to under 200 MB, which is the difference between needing a paid server and
fitting a free one, and gives the image far fewer things to patch.

The weights are read from the same signed .pt files in the bundle, so the
hashes and approvals are unchanged. tests/test_numpy_model.py proves that
these functions and the PyTorch models agree on every day of the test period.

The reader accepts only tensors of plain numbers. A .pt file is a zip with a
pickle inside, and an ordinary unpickler can be made to run code; this one
refuses every name except the three a weight file needs.
"""
from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

HIST = 20
WINDOW_LENGTHS = np.array([1, 5, 20, 1, 5, 20], dtype=np.float32)
_DTYPES = {"FloatStorage": np.dtype("<f4"), "DoubleStorage": np.dtype("<f8"), "LongStorage": np.dtype("<i8")}


class _StorageType:
    def __init__(self, name: str):
        self.dtype = _DTYPES[name]


def _rebuild(storage, offset, size, stride, *_unused):
    if len(size) == 0:
        return storage[offset].copy()
    count = int(np.prod(size))
    expected, step = [], 1
    for n in reversed(size):
        expected.insert(0, step)
        step *= n
    if tuple(stride) != tuple(expected):
        raise pickle.UnpicklingError("only contiguous tensors are supported")
    return storage[offset: offset + count].reshape(size).copy()


class _WeightsUnpickler(pickle.Unpickler):
    def __init__(self, data: bytes, archive: zipfile.ZipFile, prefix: str):
        super().__init__(io.BytesIO(data))
        self._zip, self._prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild
        if module == "torch" and name in _DTYPES:
            return _StorageType(name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a weights file")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, n = pid
        if kind != "storage" or not str(key).isdigit():
            raise pickle.UnpicklingError("unexpected record in weights file")
        arr = np.frombuffer(self._zip.read(f"{self._prefix}/data/{key}"), dtype=storage_type.dtype)
        if len(arr) != n:
            raise pickle.UnpicklingError("tensor size does not match its data")
        return arr


def load_weights(path: str) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        prefix = pkl.rsplit("/", 1)[0]
        order = f"{prefix}/byteorder"
        if order in z.namelist() and z.read(order) != b"little":
            raise pickle.UnpicklingError("big-endian weights are not supported")
        state = _WeightsUnpickler(z.read(pkl), z, prefix).load()
    return {k: np.asarray(v) for k, v in state.items()}


# ------------------------------------------------------------------ the maths
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(np.float32(0.0), x)


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class _Cell:
    """One HAR-GARCH-GRU layer; mirrors src/har_cell.HARGARCHGRUCell line by line."""

    def __init__(self, w: dict[str, np.ndarray], prefix: str):
        g = {k[len(prefix):]: v for k, v in w.items() if k.startswith(prefix)}
        self.omega = _softplus(g["garch.omega_raw"]) + np.float32(1e-8)
        total = _sigmoid(g["garch.total_raw"]) * np.float32(0.999)
        self.coefs = (_softmax(g["garch.shares_raw"]) * total / WINDOW_LENGTHS).astype(np.float32)
        self.gamma = g["gamma"]
        self.wg, self.bg = g["W_g.weight"][:, 0], g["W_g.bias"]
        self.gates = {n: (g[f"W_{n}.weight"].T, g[f"U_{n}.weight"].T, g[f"U_{n}.bias"]) for n in "zrh"}
        self.hidden = len(self.bg)

    def run(self, x: np.ndarray, eps: np.ndarray) -> np.ndarray:
        """x (B, L, F) scaled inputs, eps (B, L) raw residuals -> hidden states (B, L, H)."""
        B, L, _ = x.shape
        eps2 = eps ** 2
        seed = np.maximum(eps.var(axis=1), np.float32(1e-8))
        if L >= HIST:
            e_hist = eps2[:, -HIST:].copy()
        else:
            e_hist = np.concatenate([np.repeat(seed[:, None], HIST - L, axis=1), eps2], axis=1)
        s_hist = np.repeat(seed[:, None], HIST, axis=1)
        h = np.zeros((B, self.hidden), dtype=np.float32)
        out = np.empty((B, L, self.hidden), dtype=np.float32)
        gd, gw, gm, td, tw, tm = self.coefs
        (wz, uz, bz), (wr, ur, br), (wh, uh, bh) = (self.gates[n] for n in "zrh")
        for t in range(L):
            s2 = (self.omega
                  + gd * s_hist[:, -1] + gw * s_hist[:, -5:].sum(axis=1) + gm * s_hist.sum(axis=1)
                  + td * e_hist[:, -1] + tw * e_hist[:, -5:].sum(axis=1) + tm * e_hist.sum(axis=1))
            xt = x[:, t]
            z = _sigmoid(xt @ wz + h @ uz + bz)
            r = _sigmoid(xt @ wr + h @ ur + br)
            cand = np.tanh(xt @ wh + (r * h) @ uh + bh)
            h = np.tanh((1 - z) * h + z * cand + self.gamma * (s2[:, None] * self.wg + self.bg))
            e_hist = np.concatenate([e_hist[:, 1:], eps2[:, t: t + 1]], axis=1)
            s_hist = np.concatenate([s_hist[:, 1:], s2[:, None]], axis=1)
            out[:, t] = h
        return out


def _vol_head(h: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.sqrt(_softplus((h @ weight.T + bias)[:, 0]) + np.float32(1e-8))


class RegimeModel:
    """The champion: stacked HAR-GARCH-GRU layers, a volatility head and a regime head."""

    def __init__(self, path: str):
        w = load_weights(path)
        n = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("layers."))
        self.layers = [_Cell(w, f"layers.{i}.") for i in range(n)]
        self.vol = (w["vol_head.fc.weight"], w["vol_head.fc.bias"])
        self.reg = (w["regime_head.weight"], w["regime_head.bias"])

    def __call__(self, x: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for layer in self.layers:
            x = layer.run(x, eps)
        h = x[:, -1]
        return _vol_head(h, *self.vol), _softmax(h @ self.reg[0].T + self.reg[1])


class HARModel:
    """The one-layer benchmark without regimes."""

    def __init__(self, path: str):
        w = load_weights(path)
        self.layer = _Cell(w, "seq.cell.")
        self.vol = (w["head.fc.weight"], w["head.fc.bias"])

    def __call__(self, x: np.ndarray, eps: np.ndarray) -> np.ndarray:
        return _vol_head(self.layer.run(x, eps)[:, -1], *self.vol)
