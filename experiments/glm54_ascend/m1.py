"""One operator-selected M1 round per invocation. Never schedule the next round."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from . import round0, w_report
from .depth_evidence import evidence
from .device_guard import check_idle, check_visible
from .env_fingerprint import PLUGINS, digest, fingerprint, git, npu_snapshot
from .export_feedback import TOTAL_LIMIT, diagnostic, evidence_gaps
from .m1_job import DEPTHS, HYBRID_JOBS, MODULE, MONITORED_JOBS, RLT_JOBS, options
from .native_smoke import CheckFailed
from .npu_inventory import DEVICE_COUNT
from .one_pass_progress import HEARTBEAT_S
from .w_plan import CASES, W_JOBS, W_ROUNDS

# One native plugin owns the same two model names. Preserve the other
# Ascend entry points, including global config patches, on both sides.
RLT_PLUGINS = ",".join([p for p in PLUGINS.split(",") if p != "ascend_model"] + ["rlt"])
EXPLORE = "one-pass-explore"
DIAGNOSE = "one-pass-diagnose"
DIRECT = "one-pass-direct"
GRAPH = "decode-graph"
PREFILL = "prefill-graph"
BUCKETS = "prefill-buckets"
ACLGRAPH = "aclgraph"
HYBRID = {f"hybrid-{job}": (job,) for job in HYBRID_JOBS}
EXPLORATORY_ROUNDS = {
    EXPLORE,
    DIAGNOSE,
    DIRECT,
    GRAPH,
    PREFILL,
    BUCKETS,
    ACLGRAPH,
    *HYBRID,
    *W_ROUNDS,
}
REVIEWED_ROUNDS = {"stages", "lifecycle", "one-pass"}
ROUNDS = {
    "quick": ("L0", "L1"),
    "0B": ("L0", "L1", "0B"),
    "stages": ("native", "rlt"),
    "lifecycle": ("lifecycle",),
    "one-pass": DEPTHS,
    EXPLORE: DEPTHS,
    DIRECT: ("paired",),
    GRAPH: ("graph",),
    PREFILL: ("prefill",),
    BUCKETS: ("buckets",),
    ACLGRAPH: ("aclgraph",),
    **HYBRID,
    **W_ROUNDS,
    DIAGNOSE: ("two_pass",),
}
UNPINNED = {"image_digest", "model_revision"}
# Match the host's post-shutdown observation window. These waits never
# extend a job timeout, restart a job, or change the idle admission criteria.
RELEASE_TIMEOUT_S = 120
RELEASE_POLL_S = 5
# An isolated one-pass probe may follow a reviewed 0B checkout. No engine,
# model, native worker snapshot, smoke test, or fingerprint changes qualify.
PROBE_FILES = {
    "experiments/glm54_ascend/README.md",
    "experiments/glm54_ascend/fixtures/LICENSE.gsm8k",
    "experiments/glm54_ascend/fixtures/gsm8k-8.jsonl",
    "experiments/glm54_ascend/m1.py",
    "experiments/glm54_ascend/one_pass_trace.py",
    "experiments/glm54_ascend/probe_glm54_one_pass.py",
    "experiments/glm54_ascend/stage_probe.py",
    "tests/test_glm54_ascend_m1.py",
    "tests/test_glm54_ascend_one_pass.py",
}


def plugin_directory(run: Path) -> Path:
    """Expose this checkout's declared entry points to spawned interpreters only."""
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    root = run / "plugins"
    name, version = project["name"], project["version"]
    dist = root / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    entries = configparser.ConfigParser(interpolation=None)
    entries.read_dict(project["entry-points"])
    with (dist / "entry_points.txt").open("w") as f:
        entries.write(f)
    return root


def environment(run: Path, job: str) -> dict[str, str]:
    rlt = job in ("L0", "L1", *RLT_JOBS)
    paths = [str(Path.cwd())]
    if rlt:
        paths.append(str(run / "plugins"))
    if os.getenv("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(paths),
        VLLM_PLUGINS=RLT_PLUGINS if rlt else PLUGINS,
        VLLM_ENABLE_V1_MULTIPROCESSING="1" if job in HYBRID_JOBS or job in W_JOBS else "0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GLM54_EXCLUSIVE="1",
    )
    if job in W_JOBS:
        # Profile this launch even if the image enables cached startup plans.
        env["VLLM_ENABLE_STARTUP_PLAN"] = "0"
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    return env


def identity(data: dict) -> str:
    """Compare source bytes and checkpoint descriptors, never substitute for a revision."""
    fields = {
        "files": sorted(line for line in data["interfaces"] if " sha256=" in line),
        "checkpoint": data["checkpoint"].get("sha256"),
        "shards": data["checkpoint"].get("names_sizes_sha256"),
    }
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def check_probe_parent(parent: str, head: str, state: dict) -> None:
    if (
        state["env"]["git_sha"] != parent
        or state["metrics"].get("schema", 0) < 3
        or git("rev-list", "--parents", "-1", "HEAD") != f"{head} {parent}"
    ):
        raise CheckFailed("one_pass_baseline_parent_mismatch")
    paths = git("diff", "--name-only", "--no-renames", parent, "HEAD", "--")
    if not paths or not set(paths.splitlines()) <= PROBE_FILES:
        raise CheckFailed("one_pass_unreviewed_changes")


def check_baseline(
    state: dict, data: dict, allow_unpinned: bool, *, one_pass_base_sha: str | None = None
) -> list[str]:
    previous, metrics = state["env"], state["metrics"]
    if metrics.get("round") != "0B" or metrics["status"] != "COMPLETE":
        raise CheckFailed("missing_native_baseline")
    if previous["checkpoint"]["errors"]:
        raise CheckFailed("invalid_baseline_checkpoint")
    gaps = evidence_gaps(previous, metrics)
    if one_pass_base_sha is not None:
        check_probe_parent(one_pass_base_sha, data["git_sha"], state)
    elif previous.get("git_sha") != data.get("git_sha"):
        raise CheckFailed("baseline_changed_git_sha")
    for key in ("image_config_id", "image_digest", "model_revision", "packages"):
        if previous.get(key) != data.get(key):
            raise CheckFailed(f"baseline_changed_{key}")
    if identity(previous) != identity(data):
        raise CheckFailed("baseline_changed_files")
    if gaps and not (allow_unpinned and set(gaps) <= UNPINNED):
        raise CheckFailed("baseline_incomplete")
    return gaps


def native_round(run: Path, args: argparse.Namespace, data: dict, row: dict) -> list[str]:
    directory = run / "0B"
    directory.mkdir()
    opts = argparse.Namespace(
        port=18123,
        exclusive=args.exclusive,
        plain_native=False,
        dry_run=False,
        probe_only=False,
        startup_timeout=args.timeout,
        request_timeout=180,
    )
    with (run / "0B.log").open("w") as log, redirect_stdout(log):
        code = round0.execute(directory, opts)
    state = json.loads((directory / "state.json").read_bytes())
    metrics = state["metrics"]
    row.update(
        exit=code,
        **{
            key: metrics.get(key)
            for key in (
                "phase",
                "failure",
                "command",
                "native",
                "repeats",
                "server_exit",
                "startup_s",
                "worker_snapshot",
            )
        },
    )
    workers = metrics.get("workers", {})
    row["missing_workers"] = workers.get("missing", "NOT_RUN")
    row["worker_read_errors"] = workers.get("read_errors", {})
    row["plugins"] = metrics["plugins"]
    row["empty_plugins"] = state["env"].get("empty_plugins")
    groups = workers.get("groups", [])
    if groups:
        row["group_count"] = len(groups)
        row["first_group"] = groups[0]
        row["worker_probe_errors"] = [
            {k: group[k] for k in ("ranks", "probe_error", "probe_line") if k in group}
            for group in groups
            if "probe_error" in group
        ]
    if code == 1:
        row["diagnostic"] = {
            k: diagnostic(directory / f"{k}.log") for k in ("server", "ascend", "controller")
        }
        raise CheckFailed("native_failed")
    gaps = evidence_gaps(state["env"], metrics)
    row.update(status="INCOMPLETE" if gaps else "PASS", gaps=gaps)
    if gaps and not set(gaps) <= UNPINNED:
        raise CheckFailed("native_evidence_missing")
    return check_baseline(state, data, allow_unpinned=True)


def wait_for_depth(proc, run: Path, job: str, timeout: int, row: dict) -> int:
    """A stalled driver cannot suppress the controller's heartbeat or reset its deadline."""
    start = time.monotonic()
    deadline = start + timeout
    path = run / f"{job}.json"
    while True:
        remaining = deadline - time.monotonic()
        try:
            return proc.wait(timeout=max(0, min(HEARTBEAT_S, remaining)))
        except subprocess.TimeoutExpired:
            now = time.monotonic()
            heartbeat: dict = dict(job=job, elapsed_s=round(now - start, 1))
            try:
                with path.open("rb") as snapshot:
                    data = json.load(snapshot)
                    age = time.time() - os.fstat(snapshot.fileno()).st_mtime
                heartbeat.update(phase=data["phase"], checkpoint_age_s=round(max(0, age), 1))
                for key in ("progress", "kv_by_dp"):
                    if key in data:
                        heartbeat[key] = data[key]
            except (OSError, ValueError, KeyError):
                heartbeat["phase"] = "no_snapshot"
            if job in W_JOBS:
                sample = npu_snapshot(run, f"{job}-live").get("hbm_mib_used_total", [])
                if len(sample) == DEVICE_COUNT:
                    peak = row.setdefault("sampled_hbm_mib", [0] * len(sample))
                    for i, (used, _) in enumerate(sample):
                        peak[i] = max(peak[i], used)
                    heartbeat["hbm_mib"] = [used for used, _ in sample]
            print("HEARTBEAT", json.dumps(heartbeat), flush=True)
            if now >= deadline:
                row["timeout_snapshot"] = heartbeat
                raise


def offline(run: Path, job: str, timeout: int, row: dict) -> None:
    env = environment(run, job)
    row["plugins"] = env["VLLM_PLUGINS"]
    row["command"] = f'python3 -m {MODULE}.m1_job "$RUN_DIR" {job}'
    cmd = [sys.executable, "-m", f"{MODULE}.m1_job", str(run), job]
    path = run / f"{job}.log"
    if job in MONITORED_JOBS:
        env["PYTHONUNBUFFERED"] = "1"
        # Also inherited by spawned workers. Fatal Python thread stacks go to
        # the private job log. The periodic sampler alone cannot do this.
        env["PYTHONFAULTHANDLER"] = "1"
    with path.open("wb") as log:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        started = time.monotonic()
        try:
            row["exit"] = (
                wait_for_depth(proc, run, job, timeout, row)
                if job in MONITORED_JOBS
                else proc.wait(timeout=timeout)
            )
        except subprocess.TimeoutExpired as exc:
            raise CheckFailed(f"timeout_{job}") from exc
        finally:
            prior_exit = proc.poll()
            if job in MONITORED_JOBS:
                row["wait_s"] = round(time.monotonic() - started, 3)
                row["wait_end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                if prior_exit is not None and prior_exit < 0:
                    row["child_signal"] = next(
                        (sig.name for sig in signal.Signals if sig == -prior_exit),
                        f"signal_{-prior_exit}",
                    )
            if prior_exit != 0:
                cleanup = time.monotonic()
                round0.stop_server(proc, row)
                if job in MONITORED_JOBS:
                    row["cleanup_s"] = round(time.monotonic() - cleanup, 3)
            result = run / f"{job}.json"
            if result.exists():
                row.update(json.loads(result.read_bytes()))
            if "exit" not in row:
                row.update(status="FAIL", exit=proc.returncode, diagnostic=diagnostic(path))
            if job in MONITORED_JOBS and prior_exit != 0:
                try:
                    row["local_evidence"] = evidence(run, job)
                except (OSError, ValueError, OverflowError) as exc:
                    row["evidence_error"] = type(exc).__name__
    if row["exit"] or row.get("status") != "PASS":
        row.update(status="FAIL", diagnostic=diagnostic(path))
        raise CheckFailed(f"failed_{job}")


def wait_for_hbm(run: Path, *, exclusive: bool) -> float:
    """Allow the previous engine's idle, process-free HBM readings to settle."""
    start = time.monotonic()
    while True:
        try:
            check_idle(npu_snapshot(run, "between-depths"), exclusive=exclusive)
            return round(time.monotonic() - start, 3)
        except CheckFailed as exc:
            remaining = RELEASE_TIMEOUT_S - (time.monotonic() - start)
            if str(exc) != "npu_busy_above_idle_baseline" or remaining <= 0:
                raise
            time.sleep(min(RELEASE_POLL_S, remaining))


def run_plan(run: Path, args: argparse.Namespace, summary: dict) -> None:
    model = Path(os.environ["MODEL_DIR"]) if os.getenv("MODEL_DIR") else None
    data = fingerprint(run, model)
    (run / "environment.json").write_text(json.dumps(data))
    summary["environment"] = {k: v for k, v in data.items() if k != "interfaces"}
    summary["fingerprint"] = identity(data)
    jobs = ROUNDS[args.round]
    summary["jobs"] = {job: {"status": "NOT_RUN"} for job in jobs}
    settings = summary["settings"] = dict(
        budget=2048,
        gsm_limit=args.gsm_limit,
        gsm_sha256=None,
        timeout_s=args.timeout,
        allow_unpinned=args.allow_unpinned,
        expected_fingerprint=args.expect_fingerprint,
    )
    if args.round in EXPLORATORY_ROUNDS:
        # Never load a failed baseline, or present this result as qualification.
        if args.baseline or args.one_pass_base_sha or not args.expect_fingerprint:
            raise CheckFailed("exploration_requires_fingerprint_without_baseline")
        settings["exploratory"] = True
        summary.update(
            scope="diagnostic" if args.round == DIAGNOSE else "exploratory",
            baseline_0B="NOT_USED",
            reference={
                GRAPH: "rlt_eager_dispatch",
                PREFILL: "rlt_eager_prefill",
                BUCKETS: "rlt_eager_prefill",
                ACLGRAPH: {"decode": "rlt_eager_dispatch", "prefill": "rlt_eager_prefill"},
                **dict.fromkeys(HYBRID, "rlt_hybrid_smoke"),
                **dict.fromkeys(W_ROUNDS, "native_full_depth_auto_kv"),
            }.get(args.round, "two_pass"),
            gaps=["no_reviewed_0B", *sorted(key for key in UNPINNED if not data.get(key))],
        )
    if args.round in W_ROUNDS:
        settings["kv_allocation"] = "auto"
        settings["sharegpt_sha256"] = os.getenv("RLT_SHAREGPT_SHA256")
        summary["gaps"].extend(["synchronous_scheduler", "offline_stream"])
    if args.round in (DIAGNOSE, DIRECT):
        # Both modes first reproduce the original thinking-prompt fingerprint.
        if not re.fullmatch("[0-9a-f]{64}", args.expect_inputs or ""):
            raise CheckFailed("diagnostic_requires_input_digest")
        settings["expected_inputs"] = args.expect_inputs
        if args.round == DIAGNOSE:
            settings["diagnostic"] = True
            summary["jobs"]["one_pass"] = {"status": "NOT_RUN"}
        else:
            settings["direct"] = True
    if args.round in (DIAGNOSE, DIRECT) or (
        args.round in ("one-pass", EXPLORE) and args.gsm_sample
    ):
        from .probe_glm54_one_pass import GSM_SAMPLE_SIZE

        settings.update(gsm_sample=True, gsm_limit=GSM_SAMPLE_SIZE)
    if args.dry_run:
        summary["status"] = "DRY_RUN"
        return
    check_idle(data["before"], exclusive=args.exclusive)
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    check_visible(visible)
    settings["visible"] = visible
    if data.get("dirty") is not False or not data["git_sha"]:
        raise CheckFailed("checkout_dirty_or_unknown")
    if args.expect_fingerprint and args.expect_fingerprint != identity(data):
        raise CheckFailed("round0a_fingerprint_mismatch")
    if data["unresolved"] or not data["interfaces"]:
        raise CheckFailed("unresolved_ascend_interfaces")
    if args.round != "quick" and (not model or data["checkpoint"]["errors"]):
        raise CheckFailed("invalid_checkpoint")
    if args.baseline:
        state = json.loads((args.baseline / "state.json").read_bytes())
        summary["baseline_git_sha"] = state["env"]["git_sha"]
        summary["gaps"] = check_baseline(
            state,
            data,
            args.allow_unpinned,
            one_pass_base_sha=args.one_pass_base_sha if args.round == "one-pass" else None,
        )
        summary["baseline_utc"] = state["metrics"]["started_utc"]
    if args.round == "stages" and shutil.disk_usage(run).free < 60 * 2**30:
        raise CheckFailed("need_60_GiB_for_local_traces")
    if settings["gsm_limit"]:
        from .probe_glm54_one_pass import GSM_SAMPLE, gsm_cases

        path = GSM_SAMPLE if settings.get("gsm_sample") else Path(os.environ.get("GSM8K_JSONL", ""))
        if not path.is_file():
            raise CheckFailed("missing_local_gsm8k_test_jsonl")
        settings["gsm_sha256"] = digest(path)
        gsm_cases(settings)  # Reject an invalid split before loading any weights.
    (run / "settings.json").write_text(json.dumps(settings))
    plugin_directory(run)
    for job in jobs:
        summary["phase"] = job
        print(f"Starting {job}", flush=True)
        row = summary["jobs"][job]
        row["status"] = "FAIL"
        start = time.monotonic()
        try:
            if job == "0B":
                summary["gaps"] = native_round(run, args, data, row)
            else:
                if job == "one_pass" or (job in W_JOBS and job != jobs[0]):
                    row["release_wait_s"] = wait_for_hbm(run, exclusive=args.exclusive)
                if job not in ("L0", "L1"):
                    row["engine"] = options(job, settings["budget"])
                offline(run, job, args.timeout, row)
        finally:
            row["elapsed_s"] = round(time.monotonic() - start, 3)
            if job in W_JOBS:
                summary["comparison"] = w_report.compare(summary["jobs"])
                # Preserve earlier arms if a later engine fails or runs overnight.
                (run / "w-progress.md").write_text(w_report.tables(summary))
        print(f"{job} {row['status']}", flush=True)
    if args.round in W_ROUNDS:
        summary["w_complete"] = all(
            row["status"] == "PASS" and len(row["cases"]) == len(CASES)
            for row in summary["jobs"].values()
        )
    summary.update(status="INCOMPLETE" if summary.get("gaps") else "PASS", phase="done")


def feedback(summary: dict) -> str:
    header = (
        f"# GLM-5.4 Ascend · {summary['round']} · {summary['status']}\n\n"
        f"Phase {summary['phase']} · exit {summary['exit']} · {summary['elapsed_s']} s\n\n"
        "Scope is this round only. All unlisted checks are N/A.\n\n"
    )
    limit = TOTAL_LIMIT - len(header.encode()) - 32
    if summary["round"] in W_ROUNDS:
        meta = {
            k: summary.get(k)
            for k in (
                "scope",
                "gaps",
                "fingerprint",
                "baseline_0B",
                "error",
                "controller",
                "settings",
                "after",
            )
        }
        meta["git_sha"] = summary.get("environment", {}).get("git_sha")
        compact = json.dumps(meta, separators=(",", ":")) + "\n" + w_report.tables(summary)
        if len(compact.encode()) < limit:
            return header + compact
    body = json.dumps(summary, indent=2, allow_nan=False)
    if len(body) > limit:
        body = json.dumps(summary, separators=(",", ":"), allow_nan=False)
    if len(body) > limit:
        # Always leave a parseable record. Never cut a JSON string or a stack frame.
        brief = {
            "omitted": "see local summary.json",
            "git_sha": summary["environment"]["git_sha"],
            "round": summary["round"],
            "status": summary["status"],
            "exit": summary["exit"],
            "error": summary.get("error"),
            "phase": summary["phase"],
            "jobs": {k: v["status"] for k, v in summary["jobs"].items()},
        }
        progress = {
            k: v.get("timeout_snapshot", v.get("progress"))
            for k, v in summary["jobs"].items()
            if k in MONITORED_JOBS and ("timeout_snapshot" in v or "progress" in v)
        }
        body = json.dumps(dict(brief, progress=progress)) if progress else json.dumps(brief)
        if len(body) > limit:
            body = json.dumps(brief)
    return header + "```json\n" + body + "\n```\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=ROUNDS, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "glm54-m1-runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exclusive", action="store_true", help="confirm eight dedicated NPUs")
    parser.add_argument("--expect-fingerprint", help="approved interface/descriptor hash")
    parser.add_argument("--expect-inputs", help="previous depth tokenizer inputs_sha256")
    parser.add_argument("--baseline", type=Path, help="reviewed 0B directory containing state.json")
    parser.add_argument(
        "--one-pass-base-sha", help="reviewed 0B parent commit for a probe-only change"
    )
    parser.add_argument("--allow-unpinned", action="store_true", help="diagnosis only, exit 2")
    parser.add_argument("--timeout", type=int, default=3600, help="job or 0B startup timeout (s)")
    gsm = parser.add_mutually_exclusive_group()
    gsm.add_argument("--gsm-limit", type=int, default=0, help="depth comparison, local GSM8K_JSONL")
    gsm.add_argument(
        "--gsm-sample", action="store_true", help="depth comparison, bundled GSM8K sample"
    )
    args = parser.parse_args()
    if args.one_pass_base_sha is not None and (
        args.round != "one-pass"
        or not args.baseline
        or not args.expect_fingerprint
        or not re.fullmatch("[0-9a-f]{40}", args.one_pass_base_sha)
    ):
        parser.error(
            "--one-pass-base-sha requires one-pass, --baseline, --expect-fingerprint and a full SHA"
        )
    if args.round in EXPLORATORY_ROUNDS and (args.baseline or not args.expect_fingerprint):
        parser.error(f"{args.round} requires --expect-fingerprint and no --baseline")
    if args.round in (DIAGNOSE, DIRECT):
        if not re.fullmatch("[0-9a-f]{64}", args.expect_inputs or ""):
            parser.error(f"{args.round} requires --expect-inputs with a SHA-256 digest")
    elif args.expect_inputs is not None:
        parser.error("--expect-inputs applies only to one-pass-diagnose or one-pass-direct")
    if not 0 <= args.gsm_limit <= 256 or (
        (args.gsm_limit or args.gsm_sample) and args.round not in ("one-pass", EXPLORE)
    ):
        parser.error("GSM8K requires a depth comparison and --gsm-sample or --gsm-limit 0..256")
    if args.timeout <= 0 or (
        args.expect_fingerprint and not re.fullmatch("[0-9a-f]{64}", args.expect_fingerprint)
    ):
        parser.error("invalid timeout or fingerprint")
    if not args.dry_run and (args.round in REVIEWED_ROUNDS) != bool(args.baseline):
        parser.error("only stages, lifecycle and one-pass require --baseline")
    root = args.output_root.resolve()
    if root.is_relative_to(Path.cwd()):
        parser.error("use an output directory outside the checkout")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="m1-", dir=root))
    print(f"RUN_DIR={run}", flush=True)
    signal.signal(signal.SIGTERM, round0.interrupted)
    summary: dict[str, Any] = dict(
        round=args.round,
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        phase="preflight",
        status="FAIL",
    )
    start = time.monotonic()
    try:
        run_plan(run, args, summary)
    except (Exception, KeyboardInterrupt) as exc:
        (run / "controller.log").write_text(traceback.format_exc())
        summary.update(
            status="FAIL", error=str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
        )
        summary["controller"] = diagnostic(run / "controller.log")
    if not args.dry_run:
        summary["after"] = npu_snapshot(run, "after")
    code = {"PASS": 0, "DRY_RUN": 0, "INCOMPLETE": 2}.get(summary["status"], 1)
    summary.update(elapsed_s=round(time.monotonic() - start, 3), exit=code)
    (run / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    path = run / "feedback.md"
    path.write_bytes(feedback(summary).encode())
    print(f"RESULT={summary['status']}\nRETURN_FILE={path}\nFEEDBACK_BYTES={path.stat().st_size}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
