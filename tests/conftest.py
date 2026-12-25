import json
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from volengine.config import load_config  # noqa: E402
from volengine.registry import Registry  # noqa: E402

LEGACY = "vol-20261223-v1"          # the first bundle, kept so old forecasts can be reproduced
PROD_REGISTRY = os.path.join(ROOT, "registry", "models")


def _prod_model_id():
    ids = sorted(os.listdir(PROD_REGISTRY)) if os.path.isdir(PROD_REGISTRY) else []
    if not ids:
        pytest.skip("no trained bundle in registry/; run `python -m volengine train` first")
    return ids[-1]


@pytest.fixture(scope="session")
def base_cfg():
    return load_config()


def _sandbox(tmp_path, base_cfg, model_id):
    """A fresh registry + logs holding a copy of the trained production bundle,
    registered as SHADOW, owned by a test owner. Production logs are untouched."""
    reg_dir, logs_dir = tmp_path / "registry", tmp_path / "logs"
    stage = tmp_path / "stage"
    shutil.copytree(os.path.join(PROD_REGISTRY, model_id), stage)
    with open(stage / "manifest.json") as fh:
        prod = json.load(fh)
    os.remove(stage / "manifest.json")
    cfg = base_cfg.copy_with(**{"governance.registry_dir": str(reg_dir), "governance.logs_dir": str(logs_dir)})
    reg = Registry(str(reg_dir), str(logs_dir))
    meta = {k: v for k, v in prod.items() if k not in ("model_id", "owner", "created_at", "files", "bundle_hash")}
    # serving-logic tests need an approvable bundle, whatever the real verdict;
    # this flag exists only in the temporary test registry
    meta["validation"] = {"passed": True, "reasons": ["forced in test fixture"]}
    reg.register(model_id, str(stage), prod["owner"], meta)
    return {"cfg": cfg, "reg": reg, "model_id": model_id, "owner": prod["owner"], "tmp": tmp_path,
            "prod_validation": prod["validation"]}


@pytest.fixture()
def sandbox(tmp_path, base_cfg):
    return _sandbox(tmp_path, base_cfg, _prod_model_id())


@pytest.fixture()
def legacy(tmp_path, base_cfg):
    return _sandbox(tmp_path, base_cfg, LEGACY)
