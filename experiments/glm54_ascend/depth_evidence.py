"""Read-only, bounded evidence from a depth run. No model, service or NPU imports."""

from __future__ import annotations

import argparse
import calendar
import json
import os
import re
import subprocess
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path

UTC = "%Y-%m-%dT%H:%M:%SZ"
FATAL = re.compile(
    r"Fatal Python error: (Segmentation fault|Aborted|Bus error|Illegal instruction)"
)
FRAME = re.compile(
    r'File "(?:[^"]*/)?((?:vllm|vllm_ascend|glm54_ascend|torch|torch_npu|zmq)/[\w/]+\.py)'
    r'", line (\d+),? in ([\w<>]+)'
)
WORKER = re.compile(r"Worker proc [\w:-]+ died unexpectedly \(exit code: (-?\d+)\)")


def token_receipt(path: Path) -> dict:
    """Each line contains a nonempty token_ids delta. Lines and tokens are distinct."""
    if not path.is_file():
        return {"available": False}
    lines = tokens = malformed = empty = discontinuities = short = smoke = 0
    last: dict = {}
    with path.open("rb") as stream:
        for raw in stream:
            lines += 1
            try:
                row = json.loads(raw)
                stage, case, offset = row["stage"], row["case"], row["offset"]
                ids, utc = row["token_ids"], row["utc"]
                datetime.strptime(utc, UTC)
                if (
                    type(offset) is not int
                    or offset < 0
                    or not re.fullmatch(r"[a-z0-9_]{1,40}", stage)
                    or not re.fullmatch(r"[a-z0-9_]{1,40}", case)
                    or not isinstance(ids, list)
                    or any(type(t) is not int or t < 0 for t in ids)
                ):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                malformed += 1
                continue
            if not ids:
                empty += 1
                continue
            same = (stage, case) == (last.get("stage"), last.get("case"))
            if offset != (last["end"] if same else 0):
                discontinuities += 1
            tokens += len(ids)
            if stage == "short":
                short += len(ids)
            if stage == "smoke":
                smoke += len(ids)
            last = dict(
                stage=stage,
                case=case,
                utc=utc,
                offset=offset,
                count=len(ids),
                end=offset + len(ids),
            )
    return dict(
        available=True,
        lines=lines,
        tokens=tokens,
        smoke=smoke,
        short=short,
        last=last,
        malformed=malformed,
        empty=empty,
        discontinuities=discontinuities,
    )


def fatal_receipt(path: Path) -> dict:
    """Keep only recognized fatal errors and frames on the faulting Python thread."""
    result: dict = {}
    current = False
    if not path.is_file():
        return result
    with path.open("rb") as log:
        for raw in iter(lambda: log.readline(32768), b""):
            line = raw.decode(errors="replace")
            if worker := WORKER.search(line):
                result.setdefault("worker_exit", int(worker[1]))
            if fatal := FATAL.search(line):
                result.setdefault("fatal", fatal[1])
                current = False
            elif "fatal" in result and re.search(r"Current thread 0x[0-9a-fA-F]+", line):
                current = "frames" not in result
                result.setdefault("frames", [])
            elif re.search(r"Thread 0x[0-9a-fA-F]+|Extension modules:|Traceback \(", line):
                current = False
            elif current and len(result["frames"]) < 5 and (frame := FRAME.search(line)):
                result["frames"].append(f"{frame[1][-100:]}:{frame[2]} {frame[3][:60]}")
    return result


def last_heartbeats(path: Path, job: str) -> list[dict]:
    """Retain counters, never raw driver output. Missing counters stay missing."""
    if not path.is_file():
        return []
    ticks: deque[dict] = deque(maxlen=2)
    with path.open("rb") as log:
        for line in log:
            if not line.startswith(b"HEARTBEAT "):
                continue
            try:
                row = json.loads(line[len(b"HEARTBEAT ") :])
                if row["job"] != job:
                    continue
                point = row.get("progress", {})
                counters = {k: row[k] for k in ("elapsed_s", "checkpoint_age_s") if k in row}
                counters.update(
                    {
                        k: point[k]
                        for k in (
                            "stage_s",
                            "engine_steps",
                            "engine_tokens",
                            "completed",
                            "positions",
                        )
                        if k in point
                    }
                )
                ticks.append(
                    {
                        k: v
                        for k, v in counters.items()
                        if type(v) in (int, float) and 0 <= v < float("inf")
                    }
                )
            except (ValueError, KeyError, TypeError):
                continue
    return list(ticks)


def evidence(run: Path, job: str) -> dict:
    result = dict(
        tokens=token_receipt(run / f"{job}-tokens.jsonl"),
        fatal=fatal_receipt(run / f"{job}.log"),
    )
    stacks = run / f"{job}-stacks.log"
    if stacks.is_file():
        with stacks.open("rb") as stream:
            header = re.fullmatch(
                rb"Periodic samples every (\d+)s from ([\dT:Z-]+)\.", next(stream, b"").strip()
            )
            samples = sum(line.startswith(b"Timeout (") for line in stream)
        if header:
            start = datetime.strptime(header[2].decode(), UTC)
            # This is a nominal schedule, not an observed crash timestamp.
            scheduled = start + timedelta(seconds=int(header[1]) * samples)
            result["periodic"] = dict(
                headers=samples,
                started_utc=start.strftime(UTC),
                last_scheduled_utc=scheduled.strftime(UTC) if samples else None,
            )
            last = result["tokens"].get("last")
            if samples and last:
                delta = datetime.strptime(last["utc"], UTC) - scheduled
                result["periodic"]["last_token_minus_schedule_s"] = int(delta.total_seconds())
    return result


# Host-only and opt-in. Do not dump cores or return journal text, paths or addresses.
WINDOW_BEFORE_S = 60
WINDOW_AFTER_S = 30
LOG_TAIL_BYTES = 1024 * 1024
MAX_FILES = 32
STAMP = re.compile(r"(\d{4}-\d\d-\d\d)[ T-](\d\d:\d\d:\d\d)")
ALERTS = {
    "segv": re.compile(r"segfault|SIGSEGV|segmentation fault|unhandled.*fault", re.I),
    "memory": re.compile(r"out of memory|oom.kill|killed process", re.I),
    "device": re.compile(
        r"(ascend|davinci|aicore|aicpu|npu|hccl|smmu|devdrv).*(fail|fault|error|timeout|exception|reset)",
        re.I,
    ),
    "error_level": re.compile(r"\[(ERROR|EXCEPTION|FATAL)\]", re.I),
}


def read_command(argv: list[str]) -> str | None:
    try:
        data = subprocess.check_output(
            argv,
            timeout=20,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(os.environ, LC_ALL="C", SYSTEMD_COLORS="0"),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return data.decode(errors="replace")


def alerts(lines) -> dict:
    counts: Counter[str] = Counter()
    total = 0
    for line in lines:
        total += 1
        counts.update(key for key, pattern in ALERTS.items() if pattern.search(line))
    return dict(lines=total, markers=dict(counts))


def ascend_logs(root: Path, window: tuple[float, float] | None) -> dict:
    """Sample plain text logs only. Shared device lines must carry a host-local timestamp."""
    if not root.is_dir() or root.is_symlink():
        return {"available": False}
    files = []
    for path in root.rglob("*.log*"):
        try:
            if path.is_symlink() or not path.is_file() or path.suffix in (".gz", ".zip", ".zst"):
                continue
            mtime = path.stat().st_mtime
            if window is None or mtime >= window[0]:
                files.append((mtime, path))
        except OSError:
            continue
    scanned = 0
    truncated = len(files) > MAX_FILES

    def lines():
        nonlocal scanned, truncated
        for _, path in sorted(files, reverse=True)[:MAX_FILES]:
            try:
                with path.open("rb") as stream:
                    size = stream.seek(0, 2)
                    stream.seek(max(0, size - LOG_TAIL_BYTES))
                    if size > LOG_TAIL_BYTES:
                        truncated = True
                        stream.readline(LOG_TAIL_BYTES)
                    scanned += 1
                    for raw in stream.read(LOG_TAIL_BYTES).splitlines():
                        line = raw.decode(errors="replace")
                        if window:
                            stamp = STAMP.search(line)
                            if not stamp:
                                continue
                            try:
                                when = datetime.strptime(
                                    " ".join(stamp.groups()), "%Y-%m-%d %H:%M:%S"
                                ).timestamp()
                            except (ValueError, OverflowError, OSError):
                                continue
                            if not window[0] <= when <= window[1]:
                                continue
                        yield line
            except OSError:
                continue

    result = alerts(lines())
    result.update(available=bool(scanned), files=scanned, limited=truncated)
    return result


def native_frames(text: str | None, run: Path, job: str) -> dict:
    """Only describe a unique Python SIGSEGV candidate in this time window."""
    if not text:
        return {"available": False}
    candidates = [
        item
        for item in re.split(r"(?m)^\s*PID:\s+", text)[1:]
        if re.search(r"(?m)^\s*Executable:\s+\S*/python[0-9.]*\s*$", item)
        and "experiments.glm54_ascend.m1_job" in item
        and f"/{run.name} {job}" in item
        and re.search(r"(?m)^\s*Signal:\s*11\b", item)
    ]
    if len(candidates) != 1:
        return {"available": False, "candidates": len(candidates)}
    frames: list[str] = []
    for line in candidates[0].splitlines():
        if frames and "Stack trace of thread" in line:
            break
        match = re.search(r"#(\d+)\s+0x[0-9a-fA-F]+\s+([\w.]+|n/a)\s+\((?:[^)]*/)?([\w.-]+)", line)
        if match and len(frames) < 5:
            frames.append(f"#{match[1]} {match[3][:64]} {match[2][:80]}")
    return dict(available=bool(frames), candidates=1, frames=frames)


def system_window(run: Path, job: str, end: datetime) -> dict:
    """No sudo, debugger, subprocess attachment, core extraction or configuration changes."""
    point = calendar.timegm(end.timetuple())
    lo, hi = point - WINDOW_BEFORE_S, point + WINDOW_AFTER_S
    local = [datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in (lo, hi)]
    flags = ["--no-pager", "--since", local[0], "--until", local[1]]
    source = "dmesg"
    text = read_command(["dmesg", "--since", local[0], "--until", local[1]])
    if not text:
        source = "journalctl"
        text = read_command(["journalctl", "-k", "-o", "cat", "-q", "-n", "2000", *flags])
    kernel = alerts(text.splitlines()) if text else {"available": False}
    kernel.update(available=bool(text), source=source)
    core = read_command(["coredumpctl", *flags, "info", "COREDUMP_SIGNAL=11"])
    return dict(
        center_utc=end.strftime(UTC),
        kernel=kernel,
        python_core=native_frames(core, run, job),
        slog=ascend_logs(Path("/var/log/npu/slog"), (lo, hi)),
        process_logs=ascend_logs(run / f"{job}-ascend", None),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="private host WORK directory")
    parser.add_argument("--job", choices=("two_pass", "one_pass", "paired"), default="two_pass")
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--host-logs",
        action="store_true",
        help="read existing host events in a bounded time window",
    )
    args = parser.parse_args()
    paths = list((args.work / "runs").glob("m1-*/summary.json"))
    if len(paths) != 1:
        parser.error("expected exactly one finished run")
    summary = json.loads(paths[0].read_bytes())
    if (
        not re.fullmatch("[0-9a-f]{40}", args.commit)
        or summary["environment"]["git_sha"] != args.commit
    ):
        parser.error("commit mismatch")
    row = summary["jobs"][args.job]
    result = evidence(paths[0].parent, args.job)
    end = datetime.strptime(summary["started_utc"], UTC)
    end += timedelta(seconds=summary["elapsed_s"])
    result.update(
        job=args.job,
        heartbeats=last_heartbeats(args.work / "local.log", args.job),
        exit_before_shutdown=row.get("exit_before_shutdown"),
        cleanup_forced=row.get("forced_kill", False),
        worker_inventory=bool(row.get("verified_8_ranks")),
        execution_verified=bool(
            row.get("quality", {}).get("execution")
            or row.get("diagnosis", {}).get("execution")
            or all(
                row.get("depths", {}).get(key, {}).get("execution")
                for key in ("two_pass", "one_pass")
            )
        ),
        # The round end includes group cleanup and the final memory inventory.
        approx_round_end_utc=end.strftime(UTC),
    )
    if args.host_logs:
        anchor = datetime.strptime(row["wait_end_utc"], UTC) if row.get("wait_end_utc") else end
        result["host_window"] = system_window(paths[0].parent, args.job, anchor)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
