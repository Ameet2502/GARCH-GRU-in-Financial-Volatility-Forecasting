"""Configuration loading. One YAML file drives training, serving and monitoring."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "production.yaml")


@dataclass
class Config:
    raw: dict
    path: str

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def resolve(self, rel_path: str) -> str:
        """Paths in the config are relative to the project root."""
        if os.path.isabs(rel_path):
            return rel_path
        return os.path.join(PROJECT_ROOT, rel_path)

    def fingerprint(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def copy_with(self, **overrides: Any) -> "Config":
        raw = copy.deepcopy(self.raw)
        for dotted, value in overrides.items():
            node = raw
            keys = dotted.split(".")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
        return Config(raw=raw, path=self.path)


def load_config(path: str | None = None) -> Config:
    path = path or os.environ.get("VOLENGINE_CONFIG", DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, path=path)
