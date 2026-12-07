#!/usr/bin/env python3
"""Schedule qualification sessions with bounded ownership and persistent evidence."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from plan import KIT, SSD, GATES, FULL, HEAD, BASE, matrix, write, service_args
from validate import read


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["quick", "core", "full"], default="core")
    p.add_argument("--gate", choices=["all", *GATES], default="all")
    p.add_argument("--arm", choices=list("ABCD"), nargs="+", help="performance arms")
    p.add_argument("--workload", choices=FULL, nargs="+")
    p.add_argument(
        "--kv-budget", nargs="+", choices=["memory", "fixed", "roomy", "same-kv"]
    )
    p.add_argument(
        "--shared-sparse",
        action="store_true",
        help="six main services plus separate cold OFF/ON validation",
    )
    p.add_argument("--roomy-blocks", type=int, default=12288)
    p.add_argument("--roomy-bytes", type=int, default=16000000000)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--startup-timeout", type=int, default=1200)
    p.add_argument("--test-timeout", type=int, default=1800)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--hourly-rate", type=float, default=8.79)
    p.add_argument("--max-usd", type=float, default=70.32)
    p.add_argument(
        "--performance-run",
        type=Path,
        help="completed same-node performance run for standalone fail-stop",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--results",
        type=Path,
        default=Path("/workspace/results/h100-tp2-qualification"),
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    opt = p.parse_args(argv)
    if opt.shared_sparse and (opt.profile == "quick" or opt.arm):
        p.error("shared sparse needs both A/C and a formal profile")
    if (
        opt.kv_budget
        and {"roomy", "same-kv"}.intersection(opt.kv_budget)
        and (opt.gate != "performance" or len(opt.kv_budget) != 1)
    ):
        p.error("run research budgets individually with --gate performance")
    if opt.kv_budget == ["same-kv"] and (
        opt.arm or opt.shared_sparse or opt.profile != "full" or opt.workload
    ):
        p.error(
            "same-kv uses --profile full and the original unfiltered A/B/C research matrix"
        )
    gpus = opt.gpus.split(",")
    if len(set(gpus)) != 2 or not all(x.isdecimal() for x in gpus) or len(gpus) != 2:
        p.error("two distinct GPU indices required")
    if not all(
        v > 0
        for v in (
            opt.hours,
            opt.hourly_rate,
            opt.max_usd,
            opt.startup_timeout,
            opt.test_timeout,
            opt.roomy_blocks,
            opt.roomy_bytes,
        )
    ):
        p.error("positive time, capacity and cost budgets required")
    return opt


def identity():
    return hashlib.sha256((KIT / "manifest/SHA256SUMS").read_bytes()).hexdigest()


def estimate(jobs, rate=8.79):
    from budget import forecast

    return forecast(jobs, rate=rate)


def report(out, rows, plan, opt):
    from report import render

    write(out / "acceptance.json", rows)
    render(out, rows, plan, opt)


def execute_child(local, opt, seconds):
    import psutil
    from service import finish

    args = [sys.executable, str(KIT / "runner.py"), "--child", str(local)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=opt.gpus, PYTHONUNBUFFERED="1")
    import threading

    proc = subprocess.Popen(
        args,
        start_new_session=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        text=True,
        errors="replace",
    )

    def tee():
        with (local / "driver.log").open("w", buffering=1) as f:
            for line in proc.stdout:
                f.write(line)
                print(line, end="", flush=True)

    watcher = threading.Thread(target=tee, daemon=True)
    watcher.start()
    try:
        return proc.wait(seconds)
    except BaseException:
        # Only this launch and its descendants; allow them to flush diagnostics first.
        children = (
            psutil.Process(proc.pid).children(recursive=True)
            if proc.poll() is None
            else []
        )
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        finish(proc, children)
        raise
    finally:
        watcher.join(5)


def main():
    opt = options()
    if opt.child:
        from service import run

        spec = read(opt.child / "job.json")
        try:
            run(spec["job"], opt.child, argparse.Namespace(**spec["options"]))
        except BaseException as exc:
            write(
                opt.child / "error.json", dict(type=type(exc).__name__, reason=str(exc))
            )
            raise
        return 0
    jobs = matrix(opt)
    if opt.profile == "quick" and opt.gate == "all":
        jobs = [
            j
            for j in jobs
            if j["gate"] == "preflight"
            or (
                j["gate"] == "performance"
                and j["budget"] in (opt.kv_budget or ["memory"])
                and j["arm"] in (opt.arm or ["A", "C"])
            )
        ]
    if opt.dry_run:
        details = [
            dict(**j, argv=service_args(j, 18888, opt))
            if j["gate"] != "preflight"
            else j
            for j in jobs
        ]
        print(
            json.dumps(
                dict(
                    mode="DRY_RUN",
                    head=HEAD,
                    base=BASE,
                    **estimate(jobs, opt.hourly_rate),
                    jobs=details,
                ),
                indent=2,
            )
        )
        return 0
    if not os.path.ismount("/workspace"):
        raise RuntimeError("Runpod Network Volume is not mounted at /workspace")
    if Path(sys.prefix) != SSD / "venv":
        raise RuntimeError("restore local SSD runtime first")
    node = subprocess.check_output(
        ["nvidia-smi", "-i", opt.gpus, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if opt.gate == "fail-stop":
        if not opt.performance_run:
            raise ValueError(
                "standalone fail-stop requires --performance-run DIR; all-gate runs schedule it last"
            )
        prior = read(opt.performance_run / "plan.json")
        old = read(opt.performance_run / "acceptance.json")
        perf = [
            (i, j) for i, j in enumerate(prior["jobs"]) if j["gate"] == "performance"
        ]
        if (
            prior["node"] != node
            or prior["kit"] != identity()
            or prior["profile"] == "quick"
            or any(
                j.get("role") in ("shared", "same-kv") or j["budget"] == "roomy"
                for _, j in perf
            )
            or "gate-review" in old
            or not perf
            or not (opt.performance_run / "performance-summary.json").exists()
            or any(
                old.get(f"{i:02d}-performance-{j['arm']}", {}).get("status") != "PASS"
                for i, j in perf
            )
        ):
            raise ValueError(
                "missing completed formal performance evidence for this node/kit"
            )
    bound = dict(
        jobs=jobs,
        node=node,
        gpus=opt.gpus,
        kit=identity(),
        profile=opt.profile,
        roomy_blocks=opt.roomy_blocks,
        roomy_bytes=opt.roomy_bytes,
    )
    out = opt.resume or opt.results / (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    out = out.resolve()
    if not out.is_relative_to("/workspace"):
        raise ValueError("results must reside on volume")
    out.mkdir(parents=True, exist_ok=bool(opt.resume))
    locks = []
    for gpu in sorted(opt.gpus.split(",")):
        lock = open(f"/tmp/rlt-257-gpu{gpu}.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    if opt.resume:
        if read(out / "plan.json") != bound:
            raise ValueError("resume fingerprint differs")
    else:
        write(out / "plan.json", bound)
    rows = read(out / "acceptance.json") if (out / "acceptance.json").exists() else {}
    budget = min(opt.hours, opt.max_usd / opt.hourly_rate) * 3600
    elapsed = sum(v.get("seconds", 0) for v in json_lines(out / "attempts.jsonl"))
    deadline = time.monotonic() + budget - elapsed
    print("Run:", out, "plan:", estimate(jobs, opt.hourly_rate), flush=True)
    from budget import forecast

    rc = 0
    valid = []
    current = None

    def checkpoint():
        if not current:
            return
        selected = [(j, p) for j, p in valid if j["gate"] == current]
        from analysis import compare_gate, performance

        if current in ("correctness", "tp1"):
            compare_gate(current, selected, out)
        if current == "performance":
            performance(selected, out)
        if current == "lifecycle":
            from analysis import lifecycle, compare_preemption

            errors = []
            for job, path in selected:
                try:
                    lifecycle(job, path)
                except Exception as exc:
                    errors.append([job, str(exc)])
            try:
                compare_preemption(selected, out)
            except Exception as exc:
                errors.append(["cross-arm", str(exc)])
            write(out / "lifecycle-review.json", errors)
            if errors:
                raise ValueError(
                    "lifecycle mismatch or uncovered controls; see lifecycle-review.json"
                )

    try:
        for i, job in enumerate(jobs):
            if current != job["gate"]:
                checkpoint()
                current = job["gate"]
            idx = f"{i:02d}-{current}-{job['arm']}"
            prior = rows.get(idx, {})
            if current != "preflight" and prior.get("status") == "PASS":
                valid.append((job, out / prior["path"] / "service" / prior["armdir"]))
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("total time/cost budget")
            dest = out / idx / uuid.uuid4().hex[:8]
            dest.mkdir(parents=True)
            arm = "t2forced" if job.get("kind") == "forced" else "case"
            opts = {
                k: v for k, v in vars(opt).items() if isinstance(v, (str, int, float))
            }
            code = None
            started = time.monotonic()
            with tempfile.TemporaryDirectory(dir=SSD, prefix="qual-") as tmp:
                local = Path(tmp)
                write(local / "job.json", dict(job=job, options=opts))
                if current == "performance":
                    write(
                        local / "budget-context.json",
                        dict(jobs=jobs, completed=[(j, str(p)) for j, p in valid]),
                    )
                if (
                    current == "lifecycle"
                    and job.get("kind") == "forced"
                    and job["arm"] == "C"
                ):
                    ref = next(
                        p
                        for j, p in valid
                        if j["gate"] == current
                        and j.get("kind") == "forced"
                        and j["arm"] == "A"
                    )
                    shutil.copy2(
                        ref / "preempt_test.jsonl", local / "shared-history.jsonl"
                    )
                print(idx, "starting", flush=True)
                try:
                    multiplier = 2 if current == "fail-stop" else 1
                    allowance = (
                        opt.test_timeout
                        * max(
                            1,
                            len(job.get("modes", []))
                            * (
                                len(job.get("waves", []))
                                * (1 + len(job.get("rounds", [])))
                                + 1
                            ),
                        )
                        + opt.startup_timeout * multiplier
                        + 120
                    )
                    code = execute_child(local, opt, min(deadline - started, allowance))
                finally:
                    shutil.copytree(
                        local,
                        dest,
                        dirs_exist_ok=True,
                        ignore=lambda d, n: [
                            x for x in n if (Path(d) / x).is_symlink()
                        ],
                    )
                    row = dict(
                        status="PASS" if code == 0 else "FAIL",
                        job=job,
                        path=str(dest.relative_to(out)),
                        armdir=arm,
                        seconds=time.monotonic() - started,
                        exit_code=code,
                    )
                    if code != 0 and (local / "error.json").exists():
                        row["error"] = read(local / "error.json")
                        if "UNCOVERED" in row["error"]["reason"]:
                            row["status"] = "UNCOVERED"
                    write(dest / "attempt-timing.json", dict(seconds=row["seconds"]))
                    rows[idx] = row
                    with (out / "attempts.jsonl").open("a") as f:
                        print(json.dumps(row), file=f)
                    write(out / "acceptance.json", rows)
            if code:
                raise RuntimeError(f"{idx} failed; raw evidence: {dest}")
            valid.append((job, dest / "service" / arm))
            prediction = forecast(jobs, valid, opt.hourly_rate)
            write(out / "remaining-budget.json", prediction)
            print("Budget update", prediction["remaining"], flush=True)
        checkpoint()
    except BaseException as exc:
        rc = 1
        rows["gate-review"] = dict(status="FAIL", reason=str(exc), gate=current)
        print("Stopped:", repr(exc), file=sys.stderr)
    else:
        rows.pop("gate-review", None)
    finally:
        report(out, rows, jobs, opt)
    return rc


def json_lines(path):
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt("terminated")

    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
