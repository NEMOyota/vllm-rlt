"""Acceptance logic. No rented device or engine needed. Fixtures never count as H100 evidence."""

from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hooks import Qualification
from quality import (
    check_transfer,
    compare_case,
    compare_vectors,
    lines,
    read,
    save,
    verify_case,
)

DATA = Path(__file__).resolve().parents[1] / "checks/read"


def target(bundle, action, role="D"):
    return next(
        e
        for e in bundle["events"]
        if e["action"] == action
        and e["role"] == role
        and e.get("rid", "").endswith("target")
    )


@pytest.mark.parametrize("mode", ["scheduler", "http"])
def test_real_dram_event_pair(mode):
    result = verify_case(**read(DATA / (mode + "-events.json")))
    assert result == read(DATA / (mode + "-result.json")) and result["reused"]


@pytest.mark.parametrize(
    "case", ["other_handle", "late_return", "only_done", "no_close", "wrong_http_id"]
)
def test_incomplete_overlap_is_blocked(case):
    b = read(DATA / "http-events.json")
    a = target(b, "accepted")
    poll = next(
        e
        for e in b["events"]
        if e["action"] == "poll"
        and e["state"] == "PROC"
        and e["rid"] == a["rid"]
        and e["start"] > a["t"]
    )
    if case == "other_handle":
        poll["handle"] = "elsewhere"
    if case == "late_return":
        poll["start"] = a["t"] - 1
    if case == "only_done":
        b["events"].remove(poll)
    if case == "no_close":
        b["events"] = [e for e in b["events"] if e["role"] != "client"]
    if case == "wrong_http_id":
        target(b, "close", "client")["rid"] = "wrong"
    assert verify_case(**b)["status"] == "BLOCKED"


@pytest.mark.parametrize(
    "case",
    [
        "early_release",
        "early_model",
        "orphan",
        "pool",
        "sibling",
        "successor",
        "different_process",
        "duplicate_free",
        "not_same_batch",
        "not_held",
        "injected",
        "leaked_output",
    ],
)
def test_unsafe_lifetimes_rejected(case):
    b = read(DATA / "http-events.json")
    if case == "early_release":
        target(b, "free")["t"] = target(b, "accepted")["t"] - 1
    if case == "early_model":
        b["events"].append(dict(target(b, "accepted"), action="first"))
    if case == "orphan":
        b["outstanding"]["handles"] = 1
    if case == "pool":
        next(e for e in reversed(b["events"]) if e["action"] == "settled")["free"] -= 1
    if case in ("sibling", "successor"):
        b["request"][case]["success"] = False
    if case == "different_process":
        target(b, "accepted")["pid"] += 1
    if case == "duplicate_free":
        b["events"].append(target(b, "free"))
    if case == "not_same_batch":
        target(b, "destination")["batch"] += 1
    if case == "not_held":
        target(b, "accepted")["reserved"] = False
    if case == "injected":
        b["events"].append(dict(target(b, "accepted"), action="inject"))
    if case == "leaked_output":
        b["request"]["target"]["ids"] = [7]
    with pytest.raises(ValueError):
        verify_case(**b)


def test_frames_tail(tmp_path):
    f = tmp_path / "partial"
    f.write_bytes(b'{"one":2}\n{"two":')
    assert lines(f) == [{"one": 2}]


@pytest.mark.parametrize(
    "case", ["active", "sent_pages", "fields", "canary", "missing_owner"]
)
def test_damage(case):
    ref = {
        "length": 8,
        "fields": {"a": "hash"},
        "active": {"a": "active"},
        "sent_pages": {"a": "page"},
    }
    got = dict(deepcopy(ref), guard_before=[1], guard_after=[1], exhaustive=False)
    if case == "canary":
        got["guard_after"] = [2]
    elif case == "missing_owner":
        got["fields"] = {}
    else:
        got[case]["a"] = "modified"
    report = check_transfer({"transfers": [ref]}, {"transfers": [got]})
    assert report["status"] == ("BLOCKED" if case == "missing_owner" else "FAIL")


def vector(tmp, name, pos, token):
    f = tmp / name
    arr = np.arange(5, dtype=np.float32)
    arr[token] = 9
    np.save(f, arr)
    return {
        "file": name,
        "position": pos,
        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "row",
        "write",
        "position",
        "block",
        "width",
        "prefix",
        "checksum",
        "no_audit",
        "missing_status",
        "both_inputs",
        "both_positions",
        "delivery",
        "token",
    ],
)
def test_matched_control(tmp_path, change):
    sample = {
        "key": "unit",
        "prompt": [0],
        "identity": {"baseline": "S", "arm": "F"},
        "next_token": {"S": 3, "F": 2},
        "history": [1],
    }
    token = vector(tmp_path, "token.npy", 0, 1)
    for arm, idx in (("S", 3), ("F", 2)):
        for mode in ("local", "split"):
            b = dict(
                requests=1,
                padded_requests=1,
                live=1,
                physical=1,
                rows=[0],
                lengths=[1],
                query_start=[0, 1],
                positions=[0],
                tokens=[0],
                logits_indices=[0],
                slots=[[16]],
                tables=[[1]],
                slot_shape=[1, 1],
                table_shapes=[[1, 4]],
            )
            j = dict(deepcopy(b), positions=[1], tokens=[1], lengths=[2], slots=[[17]])
            audit = {"status": "PASS", "owners": 96}
            ids = [1, idx]
            if change == "both_inputs":
                b["tokens"] = [9]
            if change == "both_positions":
                j["positions"] = [2]
            if mode == "split" and arm == "F":
                if change == "row":
                    j["rows"] = [7]
                if change == "write":
                    j["slots"] = [[18]]
                if change == "position":
                    j["positions"] = [2]
                if change == "block":
                    j["tables"] = [[2]]
                if change == "width":
                    j["physical"] = 8
                if change == "prefix":
                    ids[0] = 2
                if change == "no_audit":
                    audit = {}
                if change == "missing_status":
                    audit = {"owners": 96}
                if change == "delivery":
                    ids[-1] = 1
                if change == "token":
                    idx = 3
            last = vector(tmp_path, arm + mode + ".npy", 1, idx)
            roles = (
                {
                    "P": {"vectors": [token], "geometry": [b]},
                    "D": {"vectors": [last], "geometry": [j]},
                }
                if mode == "split"
                else {"P": {"vectors": [token, last], "geometry": [b, j]}}
            )
            save(
                tmp_path / arm / "unit" / mode / "results.json",
                dict(roles=roles, ids=ids, transfer=audit),
            )
    if change == "checksum":
        (tmp_path / "token.npy").write_bytes(b"damaged")
    if change in ("prefix", "checksum"):
        with pytest.raises(ValueError):
            compare_case(tmp_path, sample)
    else:
        result = compare_case(tmp_path, sample)
        assert result["status"] == ("MATCHED" if change == "none" else "BLOCKED")
        assert result["detail"]["split"]["at_target"]["max_abs"] == (
            0 if change == "token" else 7
        )


def test_capture_before_forcing_and_hook_release(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("PD261_ROLE", "P")
    monkeypatch.setenv("PD261_OUT", str(tmp_path / "S"))
    d = tmp_path / "S" / "case" / "local"
    d.mkdir(parents=True)
    w = Qualification()
    ordinary = torch.tensor([[3.0, 4.0, 5.0]])
    r = w.model_runner = SimpleNamespace(
        execute_model=lambda x: x,
        kv_connector=None,
        block_tables=SimpleNamespace(num_blocks=SimpleNamespace(np=np.array([[1]]))),
        prepare_attn=lambda b: ((torch.tensor([[1, 0]]),), torch.tensor([[16]])),
        model_state=SimpleNamespace(compute_sample_logits=lambda: ordinary),
    )
    b = SimpleNamespace(
        num_tokens=1,
        num_tokens_after_padding=1,
        num_reqs=1,
        num_reqs_after_padding=1,
        idx_mapping=torch.tensor([0]),
        seq_lens=torch.tensor([1]),
        query_start_loc=torch.tensor([0, 1]),
        positions=torch.tensor([0]),
        input_ids=torch.tensor([0]),
        logits_indices=torch.tensor([0]),
    )
    with patch(
        "vllm.distributed.get_tp_group", return_value=SimpleNamespace(rank_in_group=0)
    ):
        w.observe_case(True, "case", [0], 1, True, True)
        r.prepare_attn(b)
        assert r.model_state.compute_sample_logits().argmax() == 0
        b.positions = torch.tensor([1])
        r.prepare_attn(b)
        assert r.model_state.compute_sample_logits().argmax() == 2
        report = w.observe_case(False)
    assert report["vectors"][0]["position"] == 0
    assert compare_vectors(tmp_path, *report["vectors"])["same_bytes"]
    assert torch.equal(r.model_state.compute_sample_logits(), ordinary)


def test_pinned_file_streaming_check(tmp_path):
    from qualify import verify

    file = tmp_path / "shard"
    data = bytes(range(256)) * 2200
    file.write_bytes(data)
    expected = {"shard": hashlib.sha256(data).hexdigest()}
    verify(tmp_path, expected)
    file.write_bytes(data[:-1])
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify(tmp_path, expected)
