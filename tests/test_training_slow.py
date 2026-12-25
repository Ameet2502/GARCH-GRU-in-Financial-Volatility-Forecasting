import pytest

from volengine.engine import ForecastEngine
from volengine.hybrid_training import train_hybrid_bundle
from volengine.registry import Registry
from volengine.training import train_bundle


@pytest.mark.slow
def test_training_pipeline_end_to_end(tmp_path, base_cfg):
    cfg = base_cfg.copy_with(**{"governance.registry_dir": str(tmp_path / "r"),
                                "governance.logs_dir": str(tmp_path / "l"),
                                "model.seeds": [0], "model.max_epochs": 2, "model.patience": 1})
    man = train_bundle(cfg, owner="CI", model_id="ci-model", log=lambda *a: None)
    reg = Registry(str(tmp_path / "r"), str(tmp_path / "l"))
    assert reg.status("ci-model") == "SHADOW"
    assert {"feature_params.json", "tails.json", "evaluation.json", "champion_seed0.pt"} <= set(man["files"])
    reg.verify("ci-model")


@pytest.mark.slow
def test_pilot_training_end_to_end(tmp_path, base_cfg):
    cfg = base_cfg.copy_with(**{"governance.registry_dir": str(tmp_path / "r"), "governance.logs_dir": str(tmp_path / "l"),
                                "model.seeds": [0]})
    train_hybrid_bundle(cfg, owner="CI", model_id="ci-v2", log=lambda *a: None)
    r = ForecastEngine(cfg).forecast()
    assert r["model_id"] == "ci-v2" and r["served_model"] == "gjr_vix"
