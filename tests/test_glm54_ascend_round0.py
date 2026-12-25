"""Exercise the shipped launch script with a CPU-only, local vLLM stand-in."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
import torch

from experiments.glm54_ascend import device_guard, env_fingerprint, export_feedback, worker_probe
from experiments.glm54_ascend.native_smoke import CheckFailed
from experiments.glm54_ascend.npu_inventory import IDLE_LIMIT_MIB, parse_inventory

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "experiments/glm54_ascend/run_native.sh"
# A window with no processes reported on any card. Also use this in the CLI tests.
IDLE_910B3 = (3446, 3445, 3445, 3444, 3442, 3444, 3445, 3445)


@pytest.fixture
def checkpoint(tmp_path):
    model = tmp_path / "private-model with spaces"
    model.mkdir()
    text = dict(
        model_type="glm_loop_text",
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
    )
    (model / "config.json").write_text(json.dumps({"text_config": text}))
    (model / "quant_model_description.json").write_text('{"layer": "W4A8_DYNAMIC"}')
    (model / "model.safetensors.index.json").write_text('{"weight_map":{"x":"1.safetensors"}}')
    (model / "1.safetensors").write_bytes(b"synthetic")
    return model


@pytest.fixture
def invoke(tmp_path, checkpoint):
    # The CLI is a child interpreter. Replace all device libraries in *that child only*.
    pkg = tmp_path / "vllm"
    (pkg / "entrypoints/cli").mkdir(parents=True)
    shutil.copyfile(HERE / "reference/glm54_native_stub.py", pkg / "entrypoints/cli/main.py")
    (pkg / "__init__.py").write_text(
        "from types import SimpleNamespace as NS\n"
        "from experiments.glm54_ascend.env_fingerprint import ARCHS\n"
        "ModelRegistry = NS(models={a: NS(module_name='vllm_ascend.models.glm54.model',"
        " class_name=a) for a in ARCHS})"
    )
    (pkg / "platforms.py").write_text(
        "import os\nfrom types import SimpleNamespace as NS\n"
        "current_platform = NS(device_type='npu' if os.environ['VLLM_PLUGINS'] else 'cpu')"
    )
    (pkg / "plugins.py").write_text(
        "import os, sys\ndef load_general_plugins():\n"
        "    if os.environ['STUB_MODE'] == 'rlt': sys.modules['vllm_rlt'] = object()"
    )
    (tmp_path / "torch.py").write_text(
        "import os\nfrom types import SimpleNamespace as NS\n"
        "npu = NS(device_count=lambda: 8, get_device_name=lambda i: "
        "'910B4' if i == 7 and os.environ['STUB_MODE'] == 'mixed' else 'Ascend910B3')"
    )
    (tmp_path / "vllm_ascend").mkdir()
    (tmp_path / "vllm_ascend/__init__.py").write_text("raise RuntimeError('no import expected')")
    # No actual npu-smi call even when CPU tests are run on a host with devices.
    tool = tmp_path / "npu-smi"
    tool.write_text(
        "#!/bin/sh\n"
        "cat <<'END'\n"
        + inventory_text(IDLE_910B3)
        + "\nEND\n"
        + 'if [ "$STUB_MODE" = busy ]; then echo "| 0  0 | 1123 | private-process |"; fi\n'
        + 'if [ "$STUB_MODE" = late-busy ] && [ "$#" = 1 ]; then\n'
        + '    if [ -f "$0.seen" ]; then echo "| 7 | 1123 | private-process |"; fi\n'
        + '    touch "$0.seen"\nfi\n'
    )
    tool.chmod(0o700)
    root = tmp_path / "runs"

    def launch(mode, *args, visible="0,1,2,3,4,5,6,7", port=None):
        env = dict(
            os.environ,
            STUB_MODE=mode,
            MODEL_DIR=str(checkpoint),
            PYTHONPATH=str(tmp_path),
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            ASCEND_RT_VISIBLE_DEVICES=visible,
            MODEL_REVISION="a" * 40,
            IMAGE_DIGEST="sha256:" + "b" * 64,
            VLLM_PLUGINS="rlt",
            VLLM_API_KEY="private-key",
        )
        if port is None:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
        result = subprocess.run(
            [
                "bash",
                str(LAUNCH),
                "--exclusive",
                "--output-root",
                str(root),
                "--startup-timeout",
                "1" if mode == "slow" else "10",
                "--port",
                str(port),
                *args,
            ],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert "FEEDBACK_DIR=" in result.stdout, (result.stdout, result.stderr)
        feedback = Path(result.stdout.split("FEEDBACK_DIR=")[1].splitlines()[0])
        assert {p.name for p in feedback.iterdir()} == {
            "env_fingerprint.md",
            "report.md",
            "metrics.json",
        }
        single = Path(result.stdout.split("RETURN_FILE=")[1].splitlines()[0])
        bundle = single.read_bytes()
        assert all(p.read_bytes() in bundle for p in feedback.iterdir())
        assert f"FEEDBACK_BYTES={len(bundle)}" in result.stdout
        assert b"private-" not in bundle and b"10.8.0.2" not in bundle
        assert len(bundle) < 30_000
        metrics = json.loads((feedback / "metrics.json").read_bytes())
        assert result.returncode == metrics["exit_code"]
        return feedback.parent, metrics

    return launch


def test_serial_greedy_repeats_and_incomplete_worker_evidence(invoke):
    run, metrics = invoke("ok")
    assert metrics["status"] == "INCOMPLETE" and metrics["exit_code"] == 2
    assert metrics["native"] == "PASS"
    assert (
        "--kv-cache-dtype int8 --block-size 128 --gpu-memory-utilization 0.96" in metrics["command"]
    )
    assert "missing_workers" in metrics["gaps"]
    assert metrics["workers"]["missing"] == list(range(8))
    assert metrics["worker_snapshot"] == {"ranks": list(range(8))}
    assert (run / "stub-rpc").exists()
    assert len(metrics["repeats"]) == metrics["requests_started"] == 6
    assert metrics["repeats"][1]["selected_logit_max_abs"] == 0.5
    assert metrics["repeats"][1]["first_divergence"] is None
    assert "private-completion" in (run / "sample-0-0.json").read_text()
    assert not metrics.get("forced_kill") and metrics["exit_before_shutdown"] is None
    assert metrics["server_exit"] == -15
    env = json.loads((run / "state.json").read_bytes())["env"]
    assert env["empty_plugins"]["device"] == "cpu"
    assert env["ascend_plugins"]["device"] == "npu"


def test_rank_zero_file_is_required_even_with_eight_acknowledgements(invoke):
    _, metrics = invoke("no-zero")
    assert metrics["native"] == "PASS"
    assert metrics["status"] == "INCOMPLETE" and metrics["exit_code"] == 2
    assert metrics["workers"]["missing"] == [0]
    assert metrics["workers"]["read_errors"] == {"0": "FileNotFoundError"}
    assert "missing_workers" in metrics["gaps"]


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("rpc-timeout", "worker_snapshot_rpc_failed"),
        ("duplicate", "worker_snapshot_ranks_mismatch"),
        ("no-middleware", "worker_snapshot_not_acknowledged"),
    ],
)
def test_live_snapshot_fails_closed_and_stops_server(invoke, mode, error):
    run, metrics = invoke(mode)
    assert metrics["native"] == "PASS" and metrics["requests_started"] == 6
    assert metrics["failure"] == error and metrics["phase"] == "worker_snapshot"
    assert metrics["server_exit"] == -15 and metrics["exit_code"] == 1
    if mode == "rpc-timeout":
        assert metrics["worker_snapshot"] == {"error": "TimeoutError"}
    assert (run / "stub-rpc").exists() == (mode != "no-middleware")


def test_plain_native_never_requests_live_snapshot(invoke):
    run, metrics = invoke("ok", "--plain-native")
    assert metrics["native"] == "PASS" and metrics["exit_code"] == 2
    assert "missing_workers" in metrics["gaps"]
    assert "--middleware" not in metrics["command"] and not (run / "stub-rpc").exists()


def test_only_one_successful_models_get_consumes_armed_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("GLM54_ROUND0_RUN", str(tmp_path))
    trigger = tmp_path / worker_probe.SNAPSHOT_REQUEST
    receipt = tmp_path / worker_probe.SNAPSHOT_RECEIPT
    rpc = AsyncMock(return_value=list(range(8)))
    app = NS(state=NS(engine_client=NS(collective_rpc=rpc)))

    def request(method="GET", path="/v1/models", status=200):
        req = NS(method=method, url=NS(path=path), app=app)
        response = NS(status_code=status)
        handler = AsyncMock(return_value=response)
        assert asyncio.run(worker_probe.snapshot_middleware(req, handler)) is response
        handler.assert_awaited_once_with(req)

    request()
    trigger.touch()
    request(status=401)
    request(status=500)
    request(path="/health")
    request(method="POST")
    rpc.assert_not_awaited()
    assert trigger.exists() and not receipt.exists()
    request()
    request()
    rpc.assert_awaited_once_with("glm54_snapshot", timeout=worker_probe.INVENTORY_TIMEOUT_S)
    assert not trigger.exists() and worker_probe.valid_receipt(json.loads(receipt.read_bytes()))


@pytest.mark.parametrize(
    "ranks", [[False, *range(1, 8)], [*range(7), 6], list(range(1, 8)), list(range(9))]
)
def test_receipt_must_contain_every_distinct_integer_rank(ranks):
    assert not worker_probe.valid_receipt({"ranks": ranks})


def test_saved_worker_audit_identifies_late_or_changed_files_without_rewriting(tmp_path):
    def write(rank, **fields):
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps({"rank": rank, **fields}))

    for rank in range(1, 8):
        write(rank)
    saved = worker_probe.summarize_workers(tmp_path)
    metrics = dict(round="0B", status="COMPLETE", workers=saved)
    export_feedback.save(tmp_path, {}, metrics)
    original = (tmp_path / "state.json").read_bytes()
    assert export_feedback.audit_workers(tmp_path)["read_errors"] == {0: "FileNotFoundError"}
    (tmp_path / "rank-0.json").write_text("{")
    assert export_feedback.audit_workers(tmp_path)["read_errors"] == {0: "JSONDecodeError"}
    (tmp_path / "rank-0.json").write_text('{"rank": 1}')
    assert export_feedback.audit_workers(tmp_path)["read_errors"] == {0: "rank_mismatch"}
    write(0)
    late = export_feedback.audit_workers(tmp_path)
    assert late["stored_missing"] == [0] and late["file_missing"] == [] and not late["changed"]
    assert "missing_workers" not in late["file_gaps"]
    write(2, kv_blocks=1)
    assert export_feedback.audit_workers(tmp_path)["changed"] == [2]
    assert (tmp_path / "state.json").read_bytes() == original
    assert not (tmp_path / "feedback").exists()


def test_checkout_status_has_shared_mount_time_budget(monkeypatch):
    def check(args, **kwargs):
        assert args == ["git", "status", "--porcelain"]
        assert kwargs["timeout"] == 120
        return ""

    monkeypatch.setattr(subprocess, "check_output", check)
    assert env_fingerprint.git("status", "--porcelain") == ""


@pytest.mark.parametrize(
    "mode, failure",
    [
        ("exit", "server_exited"),
        ("slow", "startup_timeout"),
        ("wrong-model", "served_model_mismatch"),
        ("wrong-prompt", "prompt_ids_changed"),
        ("empty", "empty_completion"),
        ("drift", "native_repeat_diverged"),
        ("http-error", "http_500"),
    ],
)
def test_failures_stop_and_export(invoke, mode, failure):
    run, metrics = invoke(mode)
    assert metrics["exit_code"] == 1 and metrics["failure"] == failure
    assert metrics["native"] == "FAIL"
    if mode == "exit":
        assert metrics["server_exit"] == 17
        error = metrics["diagnostics"]["server"]["first"]
        assert error == {
            "rank": "3",
            "exception": "RuntimeError",
            "frames": ["vllm_ascend/models/glm54/model.py:32 run"],
        }
    elif mode == "drift":
        assert metrics["requests_started"] == 2
        assert metrics["repeats"][-1]["first_divergence"] == 1
        assert metrics["repeats"][-1]["selected_logit_max_abs"] == 0.5
    elif mode == "http-error":
        assert b"private-body" in (run / "http-error.log").read_bytes()
    if mode != "exit":
        assert metrics["server_exit"] == -15


def test_probe_modes_and_no_expanding_device_mask(invoke):
    dry, metrics = invoke("ok", "--dry-run")
    assert metrics["status"] == "DRY_RUN" and not (dry / "ascend.log").exists()
    probe, metrics = invoke("ok", "--probe-only")
    assert metrics["status"] == "PROBE_ONLY" and not (probe / "server.log").exists()
    failed, metrics = invoke("ok", visible="0,1,2,3,4,5,6,6")
    assert metrics["failure"] == "need_eight_distinct_visible_npus"
    assert not (failed / "ascend.log").exists()
    assert len({dry, probe, failed}) == 3


def test_recheck_same_port_after_graceful_shutdown(invoke):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for _ in range(2):
        _, metrics = invoke("ok", port=port)
        assert metrics["native"] == "PASS"


@pytest.mark.parametrize("reuse", [0, 1])
def test_port_in_use_stops_before_spawn(invoke, reuse):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, reuse)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        run, metrics = invoke("ok", port=sock.getsockname()[1])
        assert metrics["failure"] == "port_unavailable"
        assert not (run / "server.log").exists()


@pytest.mark.parametrize(
    ("mode", "failure"),
    [
        ("rlt", "unexpected_model_registration"),
        ("mixed", "expected_910b3"),
    ],
)
def test_wrong_platform_or_model_never_starts_server(invoke, mode, failure):
    run, metrics = invoke(mode)
    assert metrics["native"] == "NOT_RUN" and metrics["failure"] == failure
    assert not (run / "server.log").exists()


def test_checkpoint_rejects_missing_shards_and_wrong_precision(checkpoint):
    meta = env_fingerprint.checkpoint(checkpoint)
    assert meta["errors"] == [] and meta["shards"] == 1 and meta["shard_bytes"] == 9
    assert "1.safetensors" not in str(meta)
    (checkpoint / "1.safetensors").unlink()
    (checkpoint / "quant_model_description.json").write_text('{"layer":"W8A8"}')
    assert set(env_fingerprint.checkpoint(checkpoint)["errors"]) == {
        "no_w4a8_marker",
        "missing_or_empty_weights",
    }


def test_static_scan_never_executes_or_copies_default_values(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(
        "raise RuntimeError('private-code')\n"
        "class Glm54Model(Backbone):\n"
        "    def _run_layers(self, h, /, *args, slot, key='private-default', **kw):\n"
        "        self.topk_indices_buffer = h\n"
    )
    lines = "\n".join(env_fingerprint.source_signatures(path))
    assert "class Glm54Model(Backbone)" in lines and "topk_indices_buffer" in lines
    assert "_run_layers(self, h, /, *args, slot, key=?, **kw)" in lines
    assert "private" not in lines and str(tmp_path) not in lines


def test_snapshot_detects_bad_views_and_shared_storage(tmp_path, monkeypatch):
    buffers = [torch.empty(2, 2, dtype=torch.int32) for _ in worker_probe.ANCHORS]
    impls = [
        NS(
            position_rope=None,
            has_indexer=i in worker_probe.ANCHORS,
            skip_topk=i not in worker_probe.ANCHORS,
            use_index_cache=True,
            topk_indices_buffer=buffers[((i - 26) % 28) // 4],
        )
        for i in range(106)
    ]
    for idx in range(26, 54):
        impls[idx + 28]._cache_ref = lambda idx=idx: NS(_source_ref=lambda: NS(impl=impls[idx]))
    model = NS(
        loop_layout=NS(start=26, first_loop_end=54, coda_start=82, effective_layers=106),
        config=NS(index_topk_pattern="F" * 26 + "FSSS" * 7 + "S" * 28 + "F" * 24),
        damp_gates=[NS(), NS()],
        attention_impls=impls,
    )
    runner = NS(
        get_model=lambda: NS(language_model=NS(model=model)),
        model_state=NS(),
        kv_cache_config=NS(
            num_blocks=32, kv_cache_groups=[NS(kv_cache_specs={"a": NS(block_size=128)})]
        ),
    )
    config = NS(
        model_config=NS(quantization="ascend", dtype=torch.bfloat16, enforce_eager=True),
        parallel_config=NS(enable_expert_parallel=True),
        scheduler_config=NS(
            max_num_batched_tokens=2048,
            async_scheduling_depth=2,
            disable_hybrid_kv_cache_manager=False,
            async_scheduling=True,
            enable_chunked_prefill=True,
        ),
        cache_config=NS(
            cache_dtype="int8", enable_prefix_caching=False, gpu_memory_utilization=0.96
        ),
        compilation_config=NS(static_all_moe_layers=[]),
    )
    worker = NS(model_runner=runner, vllm_config=config, rank=0)
    groups = NS(
        get_tp_group=lambda: NS(world_size=8),
        get_ep_group=lambda: NS(world_size=8),
        get_dp_group=lambda: NS(world_size=1),
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed", groups)
    monkeypatch.setenv("GLM54_ROUND0_RUN", str(tmp_path))
    assert worker_probe.NativeSnapshot.glm54_snapshot(worker) == 0
    result = json.loads((tmp_path / "rank-0.json").read_bytes())
    assert result["rank"] == 0 and not (tmp_path / "rank-0.tmp").exists()
    assert result["tp_ep_dp"] == [8, 8, 1]
    assert result["distinct_storage"] == 7 and result["bad_alias_slots"] == []
    assert result["anchor_tensors"] == ["(2, 2) torch.int32 cpu"]
    assert result["anchor_writers"] == list(worker_probe.ANCHORS)
    impls[54].topk_indices_buffer = buffers[0].T
    impls[30].topk_indices_buffer = buffers[0]
    worker_probe.describe(worker, result)
    assert result["distinct_storage"] == 6
    assert 30 in result["bad_alias_slots"] and 54 in result["bad_alias_slots"]


def test_verdict_needs_all_ranks_and_correct_geometry(tmp_path):
    record = {
        "tp_ep_dp": [8, 8, 1],
        "paired_sources": True,
        "kv_layout": [
            {"specs": {"AscendMLAAttentionSpec": 78}, "block_sizes": [128]},
            {
                "specs": {"Glm54WindowCacheSpec": 28},
                "window_sizes": [128],
                "window_sources": list(range(26, 54)),
                "block_sizes": [128],
            },
        ],
        "kv_dtype": "int8",
        "kv_blocks": 400,
        "utilization": 0.96,
        "eager": True,
        "expert_parallel": True,
        "async_scheduling": True,
        "chunked_prefill": True,
        "prefix_caching": False,
        "rlt_imported": False,
        "disable_hma": False,
        "quantization": "ascend",
        "dtype": "torch.bfloat16",
        "backbone": "vllm_ascend.models.glm54.model.Glm54Model",
        "lm": "vllm_ascend.models.glm54.model.Glm54ForCausalLM",
        "boundaries": [26, 54, 82, 106],
        "gates": ["DampGate"] * 2,
        "indexers": "F" * 26 + "FSSS" * 7 + "S" * 28 + "F" * 24,
        "distinct_storage": 7,
        "anchor_writers": list(worker_probe.ANCHORS),
        "bad_alias_slots": [],
        "later_skip": True,
        "rope_cleared": True,
        "anchor_tensors": ["(2048, 2048) torch.int32 npu"],
    }
    assert not export_feedback.valid_banks(dict(record, paired_sources=False))
    assert not export_feedback.valid_banks(dict(record, kv_dtype="auto"))
    data = {
        "git_sha": "c" * 40,
        "dirty": False,
        "interfaces": ["class Glm54Model"],
        "image_digest": "sha256:" + "b" * 64,
        "model_revision": "a" * 40,
    }
    row = dict(
        case=0,
        repeat=0,
        tokens=2,
        finish="stop",
        request_s=0.1,
        first_divergence=None,
        selected_logit_max_abs=None,
    )
    metrics: dict = dict(
        phase="evidence",
        status="COMPLETE",
        native="PASS",
        repeats=[dict(row, case=c, repeat=r) for c in range(2) for r in range(3)],
    )
    for rank in range(8):
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(dict(record, rank=rank)))
    metrics["workers"] = worker_probe.summarize_workers(tmp_path)
    assert len(metrics["workers"]["groups"]) == 1
    files, code = export_feedback.render(data, metrics)
    assert code == 0 and json.loads(files["metrics.json"])["status"] == "PASS"
    live = dict(metrics, schema=3)
    assert export_feedback.evidence_gaps(data, live) == ["missing_live_snapshot"]
    live["worker_snapshot"] = {"ranks": list(range(8))}
    assert not export_feedback.evidence_gaps(data, live)
    repeated = dict(metrics, repeats=[row] * 6)
    assert "incomplete_http_repeats" in export_feedback.evidence_gaps(data, repeated)
    assert "image_digest" in export_feedback.evidence_gaps(dict(data, image_digest=None), metrics)
    (tmp_path / "rank-7.json").write_text(json.dumps(dict(record, rank=7, distinct_storage=6)))
    (tmp_path / "rank-6.json").write_text("{")
    metrics["workers"] = worker_probe.summarize_workers(tmp_path)
    files, code = export_feedback.render(data, metrics)
    assert code == 2 and metrics["workers"]["missing"] == [6]
    assert "anchor_or_rope@[7]" in json.loads(files["metrics.json"])["gaps"]


def test_utf8_byte_budget_and_recovery_never_mix_runs(tmp_path):
    data = {"interfaces": ["接口" * 10000]}
    metrics = {"status": "INTERRUPTED", "native": "NOT_RUN", "phase": "startup"}
    export_feedback.save(tmp_path, data, metrics)
    with (tmp_path / "server.log").open("w") as log:
        log.write("private-contents" * 100000 + "\n")
        log.write("[rank5] RuntimeError: out of memory private-token\n")
    assert export_feedback.export(tmp_path) == 1
    first = tmp_path / "feedback"
    (first / "private-note").write_text("private")
    assert export_feedback.export(tmp_path) == 1
    (latest,) = [p for p in tmp_path.glob("feedback-*") if p.is_dir()]
    assert (first / "private-note").is_file()
    summary = json.loads((latest / "metrics.json").read_bytes())
    assert summary["diagnostics"]["server"]["oom_seen"] is True
    assert summary["status"] == "INTERRUPTED"
    assert (latest / "env_fingerprint.md").stat().st_size < 15_000
    payload = latest.with_suffix(".md").read_bytes()
    assert payload.count(b"```") % 2 == 0
    assert len(payload) < 30_000 and "truncated" in payload.decode() and b"private" not in payload


def test_runtime_memory_shortfall_is_separate_from_board_usage(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "[rank3] ValueError: Free memory on device (58.4/61.0 GiB) on startup "
        "is less than desired GPU memory utilization (0.96, 58.56 GiB). private text\n"
    )
    result = export_feedback.diagnostic(log)
    assert result["runtime_memory_shortfall"] == dict(
        rank="3", free_gib="58.4", total_gib="61.0", utilization="0.96", requested_gib="58.56"
    )
    assert "private" not in json.dumps(result)


def test_activity_appearing_during_preflight_stops_before_spawn(invoke):
    run, metrics = invoke("late-busy")
    assert metrics["failure"] == "npu_busy_processes"
    assert (run / "ascend.log").exists()
    assert not (run / "server.log").exists()


def test_protected_port_and_device_activity_block_before_plugins(invoke):
    for (run, metrics), error in [
        (invoke("ok", port=8078), "reserved_8078"),
        (invoke("busy"), "npu_busy_processes"),
    ]:
        assert metrics["failure"] == error
        assert not (run / "ascend.log").exists() and not (run / "server.log").exists()


def inventory_text(used):
    rows = ["| NPU Name | Health | HBM-Usage(MB) |"]
    for index, mib in enumerate(used):
        rows.append(f"| {index} 910B3 | OK | 50.0 |")
        rows.append(f"| 0 0 | 0000:01:00.0 | 0 | {mib} / 65536 |")
    rows.append("| NPU Chip | Process id | Process name | Process memory(MB) |")
    rows.extend(f"| No running processes found in NPU {i} |" for i in range(len(used)))
    return "\n".join(rows)


@pytest.mark.parametrize(
    "used", [IDLE_910B3, (3445,) * 8, (64,) * 8, (3504,) * 8, (IDLE_LIMIT_MIB,) * 8]
)
def test_idle_910b3_baselines(tmp_path, used):
    (tmp_path / "tcp").write_text("header\n")
    snapshot = parse_inventory(inventory_text(used), 0)
    assert snapshot["hbm_mib_used_total"] == [[u, 65536] for u in used]
    assert snapshot["processes_seen"] is False
    device_guard.check_idle(snapshot, exclusive=True, net=tmp_path)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"processes_seen": True}, "busy_processes"),
        ({"processes_seen": None}, "unknown_npu_processes"),
        ({"exit": 1}, "incomplete"),
        ({"model_health": [("910B3", "OK")] * 7 + [("910B3", "Alarm")]}, "healthy"),
        ({"model_health": [("910B4", "OK")] * 8}, "healthy"),
        ({"hbm_mib_used_total": [[63000, 65536]] * 8}, "busy_above"),
        ({"hbm_mib_used_total": [[3445, 65536]] * 7}, "incomplete"),
        ({"hbm_mib_used_total": [[3445, 65536]] * 7 + [[IDLE_LIMIT_MIB + 1, 65536]]}, "busy_above"),
        ({"hbm_mib_used_total": [[3445, 65536]] * 7 + [[64, 32768]]}, "capacity"),
        ({"hbm_mib_used_total": [[-1, 65536]] * 8}, "invalid_hbm"),
    ],
)
def test_hidden_listener_does_not_bypass_inventory(tmp_path, override, reason):
    (tmp_path / "tcp").write_text("header\n")
    snapshot = parse_inventory(inventory_text(IDLE_910B3), 0)
    with pytest.raises(CheckFailed, match=reason):
        device_guard.check_idle(dict(snapshot, **override), exclusive=True, net=tmp_path)


@pytest.mark.parametrize("device", ["0", "0   0"])
def test_host_and_container_parse_process_tables_without_exporting_rows(tmp_path, device):
    text = inventory_text(IDLE_910B3) + f"\n| {device} | 45678 | private-process | 12 |"
    out = subprocess.check_output(
        [sys.executable, "-I", str(LAUNCH.with_name("npu_inventory.py"))],
        input=text,
        text=True,
        cwd=tmp_path,
    )
    assert "45678" not in out and "private-process" not in out and "0000:" not in out
    host = json.loads(out)
    assert host.pop("idle_error") == "npu_busy_processes"
    assert host == json.loads(json.dumps(parse_inventory(text, 0)))


@pytest.mark.parametrize(
    "mode", ["duplicate", "no_table", "truncated", "partial", "no_hbm", "malformed_hbm"]
)
def test_reject_unverified_inventory(tmp_path, mode):
    text = inventory_text(IDLE_910B3)
    if mode == "duplicate":
        text = text.replace("| 7 910B3", "| 6 910B3")
    elif mode == "truncated":
        text = text.split("| No running")[0]
    elif mode == "partial":
        text = text.rsplit("\n", 1)[0]
    elif mode == "no_table":
        text = text.split("| NPU Chip")[0]
    elif mode == "malformed_hbm":
        text = text.replace("3446 /", "63000.0 /")
    else:
        text = text.replace("HBM-Usage", "Other")
    (tmp_path / "tcp").write_text("header\n")
    with pytest.raises(CheckFailed, match="inventory|unknown_npu_processes"):
        device_guard.check_idle(parse_inventory(text, 0), exclusive=True, net=tmp_path)


def test_idle_summary_without_process_header():
    text = inventory_text(IDLE_910B3).split("| NPU Chip")[0] + "| No running processes found |"
    assert parse_inventory(text, 0)["processes_seen"] is False
    assert parse_inventory(text + "\n| 1 0 | 45678 | busy |", 0)["processes_seen"] is True


def test_guard_requires_inventory_and_allocation_and_no_live_listener(tmp_path):
    idle = parse_inventory(inventory_text(IDLE_910B3), 0)
    tcp = tmp_path / "tcp"
    tcp.write_text("header\n")
    check = device_guard.check_idle
    check(idle, exclusive=True, net=tmp_path)
    with pytest.raises(CheckFailed, match="allocation"):
        check(idle, exclusive=False, net=tmp_path)
    with pytest.raises(CheckFailed, match="inventory"):
        check({}, exclusive=True, net=tmp_path)
    with pytest.raises(CheckFailed, match="busy"):
        check(dict(idle, hbm_mib_used_total=[[62521, 65536]] * 8), exclusive=True, net=tmp_path)
    (tmp_path / "tcp6").write_text(f"header\n 0: 00000000:{8078:04X} peer 0A\n")
    with pytest.raises(CheckFailed, match="8078_listening"):
        check(idle, exclusive=True, net=tmp_path)
