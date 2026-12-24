"""Append-only, hash-chained JSONL logs. Each record stores the hash of the one
before it, so editing or deleting any past line breaks every hash after it.
Export the latest head hash to an external store (ticket, email, WORM bucket)
to make the chain tamper-evident against someone rewriting the whole file."""
from __future__ import annotations

import glob
import hashlib
import json
import os
from datetime import datetime, timezone

GENESIS = "0" * 64


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


class HashChainLog:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def records(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def head(self) -> str:
        recs = self.records()
        return recs[-1]["hash"] if recs else GENESIS

    def append(self, kind: str, payload: dict, ts: str | None = None) -> dict:
        recs = self.records()
        rec = {"seq": len(recs), "ts": ts or datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "kind": kind, "prev_hash": recs[-1]["hash"] if recs else GENESIS, "payload": payload}
        rec["hash"] = hashlib.sha256(_canonical(rec)).hexdigest()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return rec

    def verify(self) -> dict:
        prev = GENESIS
        for i, rec in enumerate(self.records()):
            body = {k: v for k, v in rec.items() if k != "hash"}
            if rec.get("seq") != i or rec.get("prev_hash") != prev:
                return {"ok": False, "bad_seq": i, "reason": "broken link"}
            if hashlib.sha256(_canonical(body)).hexdigest() != rec.get("hash"):
                return {"ok": False, "bad_seq": i, "reason": "record altered"}
            prev = rec["hash"]
        return {"ok": True, "n_records": len(self.records()), "head": prev}


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_version() -> str:
    from .config import PROJECT_ROOT
    h = hashlib.sha256()
    for pattern in ("src/*.py", "volengine/*.py"):
        for p in sorted(glob.glob(os.path.join(PROJECT_ROOT, pattern))):
            h.update(os.path.basename(p).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()
