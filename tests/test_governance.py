import json
import os

import pytest

from volengine.audit import HashChainLog
from volengine.registry import GovernanceError, IntegrityError, Registry


def _dummy_bundle(tmp_path, name="stage"):
    d = tmp_path / name
    d.mkdir()
    (d / "weights.pt").write_bytes(b"\x00\x01weights")
    (d / "params.json").write_text('{"a": 1}')
    return str(d)


def _reg(tmp_path, passed=True, model_id="m1", owner="Owner One"):
    reg = Registry(str(tmp_path / "reg"), str(tmp_path / "logs"))
    reg.register(model_id, _dummy_bundle(tmp_path, f"stage_{model_id}"), owner,
                 {"validation": {"passed": passed, "reasons": [] if passed else ["x"]}})
    return reg


def test_new_bundle_is_shadow(tmp_path):
    assert _reg(tmp_path).status("m1") == "SHADOW"


def test_owner_cannot_self_approve(tmp_path):
    reg = _reg(tmp_path)
    with pytest.raises(GovernanceError, match="owner cannot approve"):
        reg.transition("m1", "ACTIVE", "owner one", "validator", "looks good")


def test_only_validators_approve(tmp_path):
    reg = _reg(tmp_path)
    with pytest.raises(GovernanceError, match="validator"):
        reg.transition("m1", "ACTIVE", "Someone Else", "developer", "ship it")


def test_failed_validation_blocks_approval(tmp_path):
    reg = _reg(tmp_path, passed=False)
    with pytest.raises(GovernanceError, match="validation"):
        reg.transition("m1", "ACTIVE", "Val Idator", "validator", "ok")


def test_reason_required(tmp_path):
    reg = _reg(tmp_path)
    with pytest.raises(GovernanceError, match="reason"):
        reg.transition("m1", "ACTIVE", "Val Idator", "validator", "  ")


def test_independent_validator_approves_and_anyone_can_stop(tmp_path):
    reg = _reg(tmp_path)
    reg.transition("m1", "ACTIVE", "Val Idator", "validator", "independent review passed")
    assert reg.status("m1") == "ACTIVE" and reg.serving_model() == "m1"
    reg.transition("m1", "BLOCKED", "Owner One", "owner", "data vendor outage")
    assert reg.status("m1") == "BLOCKED" and reg.serving_model() is None


def test_illegal_transition_refused(tmp_path):
    reg = _reg(tmp_path)
    reg.transition("m1", "RETIRED", "Owner One", "owner", "replaced")
    with pytest.raises(GovernanceError, match="not an allowed"):
        reg.transition("m1", "ACTIVE", "Val Idator", "validator", "bring back")


def test_approving_new_model_retires_previous(tmp_path):
    reg = _reg(tmp_path)
    reg.register("m2", _dummy_bundle(tmp_path, "stage_m2"), "Owner One", {"validation": {"passed": True}})
    reg.transition("m1", "ACTIVE", "Val Idator", "validator", "v1")
    reg.transition("m2", "ACTIVE", "Val Idator", "validator", "v2")
    assert reg.status("m1") == "RETIRED" and reg.serving_model() == "m2"


def test_bundles_are_immutable_and_tamper_evident(tmp_path):
    reg = _reg(tmp_path)
    with pytest.raises(GovernanceError, match="immutable"):
        reg.register("m1", _dummy_bundle(tmp_path, "again"), "Owner One", {})
    (tmp_path / "reg" / "models" / "m1" / "weights.pt").write_bytes(b"swapped")
    with pytest.raises(IntegrityError, match="weights.pt"):
        reg.verify("m1")
    with pytest.raises(IntegrityError):
        reg.transition("m1", "ACTIVE", "Val Idator", "validator", "should not pass")


def test_hash_chain_detects_edits_and_deletions(tmp_path):
    log = HashChainLog(str(tmp_path / "l.jsonl"))
    for i in range(5):
        log.append("x", {"i": i})
    assert log.verify()["ok"]
    lines = open(log.path).read().splitlines()
    rec = json.loads(lines[2]); rec["payload"]["i"] = 99
    edited = lines[:2] + [json.dumps(rec, sort_keys=True)] + lines[3:]
    open(log.path, "w").write("\n".join(edited) + "\n")
    assert log.verify() == {"ok": False, "bad_seq": 2, "reason": "record altered"}
    open(log.path, "w").write("\n".join(lines[:1] + lines[2:]) + "\n")
    assert not log.verify()["ok"]


def test_governance_log_is_the_source_of_truth(tmp_path):
    reg = _reg(tmp_path)
    reg.transition("m1", "ACTIVE", "Val Idator", "validator", "ok")
    again = Registry(str(tmp_path / "reg"), str(tmp_path / "logs"))
    assert again.status("m1") == "ACTIVE"
    assert again.gov.verify()["ok"]
