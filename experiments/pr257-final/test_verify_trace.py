import json

import pytest
from verify_trace import cancellation, widths


def setup(data, name, trace):
    (data / "ranks.json").write_text(json.dumps([dict(rank=i) for i in range(4)]))
    for rank in range(4):
        (data / f"{name}-r{rank}.json").write_text(json.dumps(trace))


def row(n=5):
    return dict(
        op="core",
        depth=1,
        req=["a", "b", "c", "d", "cancelwave-s4"],
        pos=[32] * 5,
        live=n,
        physical=8,
        prefill=False,
        required=True,
        path="graph",
    )


def test_missing_fourth_rank_stage_is_detected(tmp_path):
    for n in (3, 5, 6, 7):
        trace = [
            dict(row(n), physical=4 if n == 3 else 8, op=op, depth=d)
            for op, d in [("prelude", 0), ("core", 0), ("core", 1), ("core", 2), ("coda", 2)]
        ]
        setup(tmp_path, f"width{n}", trace)
    assert len(widths(tmp_path)) == 4
    (tmp_path / "width6-r3.json").write_text("[]")
    with pytest.raises(ValueError, match="rank traces"):
        widths(tmp_path)


@pytest.mark.parametrize("late,expected", [(True, True), (False, False)])
def test_receipt_order(tmp_path, late, expected):
    q = row()
    setup(tmp_path, "cancelwave", [q])
    entries = [
        dict(
            event="submit", ns=1, output=42, op="core", spans=[[r, 32, 1, False] for r in q["req"]]
        ),
        dict(event="finish", ns=2, request="cancelwave-s4", inflight=1, status="FINISHED_ABORTED"),
        dict(event="receipt", ns=3, output=42),
        dict(event="release", ns=4, request="cancelwave-s4", inflight=0),
    ]
    if not late:
        entries[1], entries[2] = entries[2], entries[1]
    (tmp_path / "receipts.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    if expected:
        assert cancellation(tmp_path)["release"]["inflight"] == 0
    else:
        with pytest.raises(ValueError, match="pending"):
            cancellation(tmp_path)


@pytest.mark.parametrize(
    "name,slot,expected", [("replacement", 4, True), ("replacement", 1, False), ("other", 4, False)]
)
def test_reuse_requires_new_request_after_release(tmp_path, name, slot, expected):
    from verify_trace import cancellation_reuse

    (tmp_path / "ranks.json").write_text('[{"rank":0}]')
    ownership = [
        ["victim", 64, 4, 33, 8, 100],
        [name, 64, slot, 64, 8, 100],
        ["afterreuse-early", 64, 4, 33, 8, 100],
    ]
    (tmp_path / "reuse-r0.json").write_text(json.dumps(ownership))
    events = [
        dict(event="submit", spans=[[name, 0, 0, True]], ns=42),
        dict(event="submit", spans=[["afterreuse-early", 0, 0, True]], ns=1),
    ]
    (tmp_path / "receipts.jsonl").write_text("\n".join(map(json.dumps, events)))
    report = cancellation_reuse(tmp_path, dict(release=dict(request="victim", ns=12)))
    assert bool(report[0]["reuse"]) == expected


def test_signed_zero_is_different_in_archived_state(tmp_path):
    import numpy as np
    from case_summary import tensor_diff

    left, right = tmp_path / "left.npz", tmp_path / "right.npz"
    np.savez(left, owner=np.array([0.0], dtype=np.float32))
    np.savez(right, owner=np.array([-0.0], dtype=np.float32))
    assert tensor_diff(left, right)["different"] == ["owner"]
