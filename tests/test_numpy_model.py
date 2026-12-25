"""The serving runtime must be the validated model, not something close to it."""
import json
import os
import pickle
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from volengine.engine import ForecastEngine
from volengine.features import HAR_INPUTS, MODEL_INPUTS, _logsumexp, windows_at
from volengine.numpy_model import HARModel, RegimeModel, load_weights

LEGACY = "vol-20261223-v1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def data(base_cfg):
    eng = ForecastEngine(base_cfg, model_id=LEGACY)
    _, _, f = eng.features()
    pos = np.arange(len(f) - 700, len(f))          # validation and test period, April 2025 included
    return eng, windows_at(f, pos, eng.mcfg["model"]["window"], MODEL_INPUTS)


def test_matches_pytorch_on_every_day(data):
    torch = pytest.importorskip("torch")
    from src.har_cell import HARGarchGRUModel
    from src.multitask_model import RegimeAwareMultiTaskGARCHGRU

    eng, (X, E) = data
    d, m = eng.registry.bundle_dir(eng.model_id), eng.mcfg["model"]
    xt, et = torch.from_numpy(X.copy()), torch.from_numpy(E.copy())
    for s in eng.manifest["seeds"]:
        path = os.path.join(d, f"champion_seed{s}.pt")
        ref = RegimeAwareMultiTaskGARCHGRU(input_size=len(MODEL_INPUTS), hidden_size=m["hidden_size"],
                                           dropout=m["dropout"], num_layers=m["num_layers"])
        ref.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            v, logits = ref.eval()(xt, et)
        vol, prob = RegimeModel(path)(X, E)
        assert vol.dtype == np.float32
        np.testing.assert_allclose(vol, v.numpy(), rtol=2e-5)
        np.testing.assert_allclose(prob, torch.softmax(logits, -1).numpy(), atol=2e-5)

        path = os.path.join(d, f"har_seed{s}.pt")
        ref = HARGarchGRUModel(input_size=len(HAR_INPUTS), hidden_size=m["hidden_size"], dropout=m["dropout"])
        ref.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            v = ref.eval()(xt[..., :len(HAR_INPUTS)], et)
        np.testing.assert_allclose(HARModel(path)(X[..., :len(HAR_INPUTS)], E), v.numpy(), rtol=2e-5)


def test_short_windows_match_too(data):
    torch = pytest.importorskip("torch")
    from src.multitask_model import RegimeAwareMultiTaskGARCHGRU

    eng, (X, E) = data
    X, E = X[:50, -10:].copy(), E[:50, -10:].copy()     # shorter than the 20-day history buffer
    path = os.path.join(eng.registry.bundle_dir(eng.model_id), "champion_seed0.pt")
    ref = RegimeAwareMultiTaskGARCHGRU()
    ref.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        v, _ = ref.eval()(torch.from_numpy(X), torch.from_numpy(E))
    np.testing.assert_allclose(RegimeModel(path)(X, E)[0], v.numpy(), rtol=2e-5)


def test_reproduces_the_validated_history(base_cfg):
    """Same numbers, day by day, as the replay file written with PyTorch when the bundle was validated."""
    import pandas as pd

    old = pd.read_csv(os.path.join(ROOT, "reports", "archive", LEGACY, "replay.csv"), parse_dates=["date"], index_col="date")
    eng = ForecastEngine(base_cfg, model_id=LEGACY)
    _, _, f = eng.features()
    new = eng.forecast_frame(f, f.index.get_indexer(old.index))
    for col in ("champion_sigma", "challenger_sigma", "champion_var_99", "champion_es_975"):
        np.testing.assert_allclose(new[col], old[col], rtol=2e-5, err_msg=col)
    np.testing.assert_allclose(new["p_stress"], old["p_stress"], atol=1e-6)


def test_weights_file_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {tmp_path}/hacked",))

    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("evil/data.pkl", pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_weights(str(path))
    assert not (tmp_path / "hacked").exists()


def test_logsumexp_matches_scipy():
    from scipy.special import logsumexp
    a = np.random.default_rng(0).normal(0, 300, (3, 3))
    np.testing.assert_allclose(_logsumexp(a, axis=0), logsumexp(a, axis=0), rtol=1e-12)
    assert _logsumexp(a[0]) == pytest.approx(logsumexp(a[0]), rel=1e-12)


def test_serving_needs_no_training_libraries():
    code = ("import sys, json, volengine.api as a, volengine.ops; "
            "r = a.get_engine().forecast(log=False); "
            "print(json.dumps([m for m in ('torch','sklearn','hmmlearn','ruptures') if m in sys.modules]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
