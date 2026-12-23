"""Model registry with integrity hashes and an approval workflow.

The governance log (hash-chained) is the single source of truth for each
model's status; there is no separate state file to drift or be edited.

Rules
- A new bundle starts in SHADOW.
- Moving a model to LIMITED or ACTIVE, or back from REVIEW, needs a
  validator who is not the model owner, and a passed validation report.
- Anyone in the workflow (owner, validator, the monitor) may move a model to
  REVIEW or BLOCKED: stopping a model must be easy, approving it must not.
- Only one model is LIMITED/ACTIVE at a time; approving a new one retires
  the previous one.
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone

from .audit import HashChainLog, file_sha256

STATUSES = ["SHADOW", "LIMITED", "ACTIVE", "REVIEW", "BLOCKED", "RETIRED"]
ALLOWED = {
    "SHADOW": {"LIMITED", "ACTIVE", "BLOCKED", "RETIRED"},
    "LIMITED": {"ACTIVE", "REVIEW", "BLOCKED", "RETIRED"},
    "ACTIVE": {"REVIEW", "BLOCKED", "RETIRED"},
    "REVIEW": {"ACTIVE", "LIMITED", "BLOCKED", "RETIRED"},
    "BLOCKED": {"REVIEW", "RETIRED"},
    "RETIRED": set(),
}
NEEDS_INDEPENDENT_APPROVAL = {"LIMITED", "ACTIVE"}
SERVING = {"LIMITED", "ACTIVE"}


class GovernanceError(Exception):
    pass


class IntegrityError(Exception):
    pass


class Registry:
    def __init__(self, root: str, logs_dir: str):
        self.root = root
        self.models_dir = os.path.join(root, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.gov = HashChainLog(os.path.join(logs_dir, "governance.jsonl"))

    # ---------------------------------------------------------------- bundles
    def bundle_dir(self, model_id: str) -> str:
        return os.path.join(self.models_dir, model_id)

    def register(self, model_id: str, staging_dir: str, owner: str, meta: dict) -> dict:
        dest = self.bundle_dir(model_id)
        if os.path.exists(dest):
            raise GovernanceError(f"model {model_id} already registered; bundles are immutable")
        shutil.copytree(staging_dir, dest)
        files = {}
        for dirpath, _, names in os.walk(dest):
            for n in sorted(names):
                full = os.path.join(dirpath, n)
                files[os.path.relpath(full, dest).replace(os.sep, "/")] = file_sha256(full)
        manifest = {"model_id": model_id, "owner": owner,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "files": files, **meta}
        manifest["bundle_hash"] = file_sha256_bytes(json.dumps(files, sort_keys=True).encode())
        with open(os.path.join(dest, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        self.gov.append("register", {"model_id": model_id, "owner": owner, "status": "SHADOW",
                                     "bundle_hash": manifest["bundle_hash"]})
        return manifest

    def manifest(self, model_id: str) -> dict:
        with open(os.path.join(self.bundle_dir(model_id), "manifest.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def verify(self, model_id: str) -> dict:
        man = self.manifest(model_id)
        d = self.bundle_dir(model_id)
        for rel, expected in man["files"].items():
            path = os.path.join(d, rel)
            if not os.path.exists(path):
                raise IntegrityError(f"{model_id}: missing file {rel}")
            if file_sha256(path) != expected:
                raise IntegrityError(f"{model_id}: file {rel} does not match its registered hash")
        if file_sha256_bytes(json.dumps(man["files"], sort_keys=True).encode()) != man["bundle_hash"]:
            raise IntegrityError(f"{model_id}: manifest file list altered")
        return man

    def list_models(self) -> list[str]:
        return sorted(os.listdir(self.models_dir))

    # ---------------------------------------------------------------- status
    def status(self, model_id: str) -> str:
        st = None
        for rec in self.gov.records():
            p = rec["payload"]
            if p.get("model_id") == model_id and "status" in p:
                st = p["status"]
        if st is None:
            raise GovernanceError(f"unknown model {model_id}")
        return st

    def serving_model(self) -> str | None:
        current = {}
        for rec in self.gov.records():
            p = rec["payload"]
            if "model_id" in p and "status" in p:
                current[p["model_id"]] = p["status"]
        live = [m for m, s in current.items() if s in SERVING]
        return live[-1] if live else None

    def latest_model(self) -> str | None:
        ids = [r["payload"]["model_id"] for r in self.gov.records() if r["kind"] == "register"]
        return ids[-1] if ids else None

    def transition(self, model_id: str, to: str, actor: str, role: str, reason: str,
                   evidence: dict | None = None) -> dict:
        to = to.upper()
        if to not in STATUSES:
            raise GovernanceError(f"unknown status {to}")
        cur = self.status(model_id)
        if to not in ALLOWED[cur]:
            raise GovernanceError(f"{model_id}: {cur} -> {to} is not an allowed transition")
        man = self.verify(model_id)
        if to in NEEDS_INDEPENDENT_APPROVAL:
            if role != "validator":
                raise GovernanceError(f"moving to {to} needs role 'validator', got '{role}'")
            if actor.strip().lower() == man["owner"].strip().lower():
                raise GovernanceError("the model owner cannot approve their own model")
            if not man.get("validation", {}).get("passed", False):
                raise GovernanceError("validation report did not pass; approval refused")
        if not reason.strip():
            raise GovernanceError("a reason is required for every status change")
        if to in SERVING:
            prev = self.serving_model()
            if prev and prev != model_id:
                self.gov.append("transition", {"model_id": prev, "from": self.status(prev), "status": "RETIRED",
                                               "actor": actor, "role": role,
                                               "reason": f"superseded by {model_id}"})
        return self.gov.append("transition", {"model_id": model_id, "from": cur, "status": to, "actor": actor,
                                              "role": role, "reason": reason, "evidence": evidence or {}})


def file_sha256_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()
