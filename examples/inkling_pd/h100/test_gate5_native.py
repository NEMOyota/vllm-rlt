"""CPU protocol and qualification checks for the native NIXL service arm."""

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from gate5_read import check_native_identity, read_delta
from qualification import jobs
from qualification_cases import Unobserved
from run import serve
from service_case import replay
from service_report import summarize


def response(payload=None, lines=()):
    res = MagicMock()
    res.__enter__.return_value = res
    res.ok = True
    res.json.return_value = payload
    res.iter_lines.return_value = lines
    return res


def receipt():
    return dict(
        do_remote_decode=False,
        do_remote_prefill=True,
        remote_request_id="p-0",
        remote_engine_id="producer-0",
        remote_host="127.0.0.1",
        remote_port=9001,
        remote_num_tokens=31,
        tp_size=1,
        remote_block_ids=[[20, 21], [37]],
    )


@pytest.mark.parametrize("count", [1, 4])
def test_native_output_through_both_endpoints(tmp_path, count):
    from bench import run_one

    descriptor = receipt()
    answers = list(range(17, 17 + count))
    p = response(dict(choices=[dict(token_ids=[999])], kv_transfer_params=descriptor))
    chunk = "data: " + json.dumps(dict(choices=[dict(token_ids=answers)]))
    d = response(lines=[chunk.encode(), b"data: [DONE]"])
    opts = SimpleNamespace(
        p="http://p", d="http://d", root=tmp_path, arm="E", workers=1, rate=0, seed=5
    )
    raw = io.StringIO()
    with patch("bench.requests.post", side_effect=[p, d]) as post:
        failures = replay([dict(index=0, input=32, output=count, arrival_s=0)], opts, run_one, raw)
    assert failures == 0
    pre, dec = post.call_args_list
    assert [c.args[0] for c in (pre, dec)] == ["http://p/v1/completions", "http://d/v1/completions"]
    pre, dec = [c.kwargs["json"] for c in (pre, dec)]
    assert (
        pre["kv_transfer_params"]["do_remote_decode"]
        and pre["max_tokens"] == 1
        and not pre["stream"]
    )
    assert dec["stream"] and dec["kv_transfer_params"] == descriptor and "vllm_xargs" not in dec
    assert (
        pre["prompt"] == dec["prompt"] and len(dec["prompt"]) == 32 and dec["max_tokens"] == count
    )
    assert json.loads(raw.getvalue().splitlines()[1])["tokens"] == answers
    path = tmp_path / "window.jsonl"
    path.write_text(raw.getvalue())
    result = summarize(path)
    assert result["completed_output_tokens_s"] == count / result["window_s"]


@pytest.mark.parametrize(
    "changes", [None, {"remote_num_tokens": 0}, {"tp_size": 2}, {"remote_block_ids": [[]]}]
)
def test_invalid_handoff_stops_before_decode(changes, tmp_path):
    from bench import run_one

    descriptor = dict(receipt(), **changes) if changes is not None else None
    with (
        patch(
            "bench.requests.post", return_value=response(dict(kv_transfer_params=descriptor))
        ) as post,
        pytest.raises(ValueError),
    ):
        run_one("p", "d", tmp_path, "native_pd", list(range(32)), 2, 0, backend="nixl", tp=1)
    assert post.call_count == 1


def metrics(count, size):
    return (
        f'vllm:nixl_bytes_transferred_count{{engine="0"}} {count}\n'
        f'vllm:nixl_bytes_transferred_sum{{engine="0"}} {size}\n'
        f'vllm:nixl_xfer_time_seconds_count{{engine="0"}} {count}\n'
        f'vllm:nixl_xfer_time_seconds_sum{{engine="0"}} {count * 0.25}\n'
    )


def test_read_proof():
    assert read_delta(metrics(2, 512), metrics(5, 2048), 3) == dict(
        completed_transfers=3, transferred_bytes=1536, transfer_duration_s=0.75
    )
    for bad in ("", metrics(2, 512), metrics(4, 2048), metrics(5, 512), metrics(5, "NaN")):
        with pytest.raises(Unobserved):
            read_delta(metrics(2, 512), bad, 3)


@pytest.mark.parametrize("role,device", [("prefill", "0"), ("decode", "1")])
def test_launch(role, device, tmp_path):
    with (
        patch.dict(os.environ, MODEL_DIR="/model", RLT_QUAL_SESSION="1"),
        patch("run.launch") as launch,
    ):
        serve(
            None,
            role,
            "native_nixl",
            1,
            device,
            tmp_path,
            tmp_path,
            8000 + int(device),
            False,
            False,
        )
    _, cmd, _, env = launch.call_args.args
    assert cmd[0] == sys.executable and "vllm.entrypoints.cli.main" in cmd[2]
    assert "--scheduler-cls" not in cmd and env["VLLM_PLUGINS"] == ""
    assert env["CUDA_VISIBLE_DEVICES"] == device
    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    assert config == dict(
        kv_connector="NixlConnector",
        kv_buffer_device="cuda",
        kv_role="kv_producer" if role == "prefill" else "kv_consumer",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={"backends": ["UCX"]},
    )


@pytest.mark.parametrize("profile,n", [("Core", 42)])
def test_e_matches_d_workloads(profile, n):
    matrix = jobs("gate5", profile)

    def conditions(arm):
        return [(r["rep"], r["budget"], r["c"], r["shape"]) for r in matrix if r["arm"] == arm]

    assert conditions("E") == conditions("D") and len(set(conditions("E"))) == n


def test_reject_plugin_runner():
    with pytest.raises(Unobserved):
        check_native_identity(dict(runner="vllm_rlt.worker.loop_runner"))


def test_v2_preserves_entire_original_prefix():
    import hashlib
    from pathlib import Path

    plan = json.loads((Path(__file__).resolve().parents[3] / "GATE5-MATRIX-V2.json").read_text())
    rows = plan["jobs"]
    assert len(rows) == 168
    assert (
        hashlib.sha256(json.dumps(rows[:126], separators=(",", ":")).encode()).hexdigest()
        == plan["legacy_plan_sha256"]
    )
    assert rows[126:] == [dict(row, arm="E") for row in rows[:126] if row["arm"] == "D"]


def test_comparison_preserves_failures_and_rejects_mismatched_arrivals(tmp_path):
    from gate5_compare import write_report
    from qualification import identity, inventory
    from qualification_cases import sha

    def save(name, obj):
        name.write_text(json.dumps(obj))

    plan = jobs("gate5", "Core")
    save(tmp_path / "gate5-plan.json", plan)
    ledger = {}
    session = tmp_path / "session"
    session.mkdir()
    (session / "gpu.csv").write_text("header\n")
    save(session / "sealed.json", inventory(session))
    reference = {}
    for arm in "ABCDE":
        job = dict(plan[0], arm=arm)
        case = tmp_path / arm
        case.mkdir()
        # Deliberate plan skew on C, and one failed request on A.
        manifest = dict(
            requests=[dict(arrival_s=int(arm == "C"))], workers=1, rate=0, mode="closed", seed=1730
        )
        save(case / "requests.jsonl", manifest)
        save(
            case / "summary.json",
            dict(completed_output_tokens_s=ord(arm), failures=int(arm == "A")),
        )
        row = dict(
            scope="hardware",
            job=job,
            status="FAIL" if arm == "A" else "PASS",
            session=str(session),
            folder=str(case),
            artifacts=inventory(case),
            seal=sha(session / "sealed.json"),
        )
        (reference if arm == "A" else ledger)[identity(job)] = row
    save(tmp_path / "gate5.json", ledger)
    save(tmp_path / "gate5-reference.json", reference)
    write_report(tmp_path)
    report = json.loads((tmp_path / "gate5-comparison.json").read_text())
    assert report["windows"][identity(dict(plan[0], arm="A"))]["metrics"]["failures"] == 1
    assert [r["right_over_left"] for r in report["paired_throughput"][:4]] == [
        None,
        None,
        69 / 68,
        68 / 66,
    ]
    assert "NOT_RUN" in (tmp_path / "gate5-comparison.md").read_text()


def test_native_startup_records_read_before_admitting_matrix(tmp_path):
    from gate5_read import smoke

    res = [
        response(dict(choices=[dict(token_ids=[999])], kv_transfer_params=receipt())),
        response(lines=[b'data: {"choices":[{"token_ids":[0,1,2,3,4,5,6,7]}]}']),
    ]
    before, after = MagicMock(), MagicMock()
    before.text, after.text = metrics(0, 0), metrics(1, 256)
    with (
        patch("requests.get", side_effect=[before, after]),
        patch("requests.post", side_effect=res),
    ):
        smoke("http://p", "http://d", tmp_path, tmp_path)
    assert json.loads((tmp_path / "native-read.json").read_text())["completed_transfers"] == 1
    assert len(json.loads((tmp_path / "request.json").read_text())["tokens"]) == 8
