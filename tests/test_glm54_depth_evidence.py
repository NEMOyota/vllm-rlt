"""Public receipts from private depth logs and optional host evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import Mock

from experiments.glm54_ascend import depth_evidence as evidence


def test_last_two_heartbeats_preserve_missing_counters_and_reject_private_strings(tmp_path):
    log = tmp_path / "local.log"

    def tick(t, job="two_pass", **fields):
        return "HEARTBEAT " + json.dumps(dict(job=job, elapsed_s=t, progress=fields)) + "\n"

    log.write_text(
        tick(660, engine_steps=233)
        + tick(690, stage_s=194.944, engine_steps="private")
        + tick(720, stage_s=226.305, engine_steps=336, engine_tokens=335)
        + tick(750, "one_pass", engine_steps=10)
        + "HEARTBEAT {"
    )
    assert evidence.last_heartbeats(log, "two_pass") == [
        dict(elapsed_s=690, stage_s=194.944),
        dict(elapsed_s=720, stage_s=226.305, engine_steps=336, engine_tokens=335),
    ]


def test_token_receipt_uses_ids_and_offsets_and_handles_torn_tail(tmp_path):
    row = dict(
        stage="short",
        case="arithmetic_en",
        utc="2026-12-26T02:19:52Z",
        token_ids=[154842],
        offset=0,
    )
    path = tmp_path / "two_pass-tokens.jsonl"
    rows = [
        dict(row, stage="smoke", case="prefill_decode", token_ids=[1, 2]),
        row,
        dict(row, offset=1, token_ids=[9, 10]),
        dict(row, offset=3, token_ids=[]),
        dict(row, offset=4),
        dict(row, offset=5, token_ids=[False]),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"offset":')
    result = evidence.token_receipt(path)
    assert result["lines"] == 7 and result["tokens"] == 6 and result["short"] == 4
    assert result["smoke"] == 2 and result["empty"] == 1 and result["malformed"] == 2
    assert result["discontinuities"] == 1 and result["last"]["end"] == 5
    assert "154842" not in json.dumps(result)
    (tmp_path / "two_pass-stacks.log").write_text(
        "Periodic samples every 120s from 2026-12-26T02:07:51Z.\n" + "Timeout (0:02:00)!\n" * 6
    )
    receipt = evidence.evidence(tmp_path, "two_pass")
    assert receipt["periodic"]["last_token_minus_schedule_s"] == 1


def test_host_evidence_is_read_only_and_matches_only_the_current_job(tmp_path, monkeypatch, capsys):
    run = tmp_path / "runs/m1-test"
    run.mkdir(parents=True)
    log = run / "two_pass-ascend"
    log.mkdir()
    (log / "plog.log").write_text("[ERROR] HCCL timeout private text\n")
    data = dict(
        started_utc="2026-12-26T02:00:00Z",
        elapsed_s=740,
        environment=dict(git_sha="f" * 40),
        jobs=dict(
            two_pass=dict(
                exit_before_shutdown=-11, forced_kill=True, wait_end_utc="2026-12-26T02:12:00Z"
            )
        ),
    )
    (run / "summary.json").write_text(json.dumps(data))
    core = """PID: 1234 (python3)
    Signal: 11 (SEGV)
    Command Line: python3 -m experiments.glm54_ascend.m1_job /private/m1-test two_pass
    Executable: /private/bin/python3.12
    Stack trace of thread 1234:
    #0 0xFF00 PyEval_Example (/private/libpython.so + 0x42)
    #1 0xFF99 n/a (libc.so.6 + 0x2)
    Stack trace of thread 1235:
    #0 0x0000 private (private.so + 0x1)
    """
    assert not evidence.native_frames(core, run, "one_pass")["available"]
    assert not evidence.native_frames(core + core, run, "two_pass")["available"]
    calls = []

    def check_output(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "dmesg":
            raise PermissionError
        if argv[0] == "journalctl":
            assert "--since" in argv and "--until" in argv
            return b"private unhandled fault\n"
        assert argv[0] == "coredumpctl" and "info" in argv and "dump" not in argv
        return core.encode()

    real = evidence.ascend_logs
    monkeypatch.setattr(
        evidence,
        "ascend_logs",
        lambda root, window: real(root, window) if window is None else {"available": False},
    )
    monkeypatch.setattr(subprocess, "check_output", check_output)
    commands = ["depth_evidence.py", str(tmp_path), "--commit", "f" * 40]
    monkeypatch.setattr(sys, "argv", commands)
    evidence.main()
    assert not calls and "host_window" not in capsys.readouterr().out
    commands.append("--host-logs")
    evidence.main()
    text = capsys.readouterr().out
    assert all(fragment not in text for fragment in ("private", "0x", "/bin/", "1234", "token_ids"))
    receipt = json.loads(text)["host_window"]
    assert calls == ["dmesg", "journalctl", "coredumpctl"]
    assert receipt["center_utc"] == data["jobs"]["two_pass"]["wait_end_utc"]
    assert receipt["kernel"]["markers"] == {"segv": 1}
    assert receipt["process_logs"]["markers"] == {"error_level": 1, "device": 1}
    assert receipt["python_core"]["frames"] == [
        "#0 libpython.so PyEval_Example",
        "#1 libc.so.6 n/a",
    ]
    assert json.loads((run / "summary.json").read_bytes()) == data


def test_device_log_receipt_filters_by_host_time_and_handles_unavailable_tools(
    tmp_path, monkeypatch
):
    from datetime import datetime

    when = datetime(2025, 1, 1, 11, 0, 0)
    (tmp_path / "slog.log").write_text(
        "[ERROR] 2025-01-01-10:00:00 HCCL timeout\n"
        "[ERROR] 2025-01-01-11:00:00 HCCL timeout\n"
        "[ERROR] no timestamp HCCL timeout\n"
    )
    result = evidence.ascend_logs(tmp_path, (when.timestamp() - 60, when.timestamp() + 30))
    assert result["lines"] == 1 and result["markers"] == {"error_level": 1, "device": 1}
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    assert evidence.read_command(["unavailable"]) is None
