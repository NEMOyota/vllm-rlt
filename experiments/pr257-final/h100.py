"""Run the pinned TP4 correctness or isolated TP2 fail-stop suite on the restored H100 SSD."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["EXP01", "EXP04", "EXP05", "EXP06"])
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--blocks", type=int, help="locally calibrated, individually serviceable H100 pool"
    )
    p.add_argument("--calibration", type=Path, help="verified RTX calibration.json")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    kit = args.kit.resolve()
    sys.path.insert(0, str(kit))
    from plan import BASE, HEAD, service_args
    from runner import execute_child, options

    if HEAD != "8388958292cc0fad05e630ef9bfb8dc3550108a2":
        raise ValueError("prepare the pinned kit first")
    devices = args.gpus.split(",")
    tp = 4 if args.case == "EXP01" else 2
    if len(devices) != tp or len(set(devices)) != tp or not all(x.isdecimal() for x in devices):
        p.error(f"select {tp} distinct GPU indices")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    opt = options(["--gate", "correctness"])
    opt.gpus = args.gpus
    gate = {
        "EXP01": "correctness",
        "EXP04": "fail-stop",
        "EXP05": "final-lifecycle",
        "EXP06": "tp1",
    }[args.case]
    if gate == "correctness":
        jobs = [dict(arm=a, tp=4) for a in "ABCDU"] + [dict(arm=a, tp=4, kind="sync") for a in "BC"]
    elif gate == "final-lifecycle":
        if not args.blocks or args.blocks < 2:
            p.error("supply the H100 block budget for the unchanged request plan")
        calibration = json.loads(args.calibration.read_text()) if args.calibration else None
        if not args.dry_run and (
            not calibration
            or not any(v["committed"] and v["post_history_replays"] for v in calibration["victims"])
        ):
            p.error("need a successful EXP02 real-victim calibration")
        workload = calibration["plan"] if calibration else dict(prompt=8, output=88, live=8)
        jobs = [
            dict(
                arm=arm,
                tp=2,
                blocks=args.blocks if mode == "tight" else 3072,
                scenario=scenario,
                pool=mode,
                workload=workload,
            )
            for scenario in ("natural", "async-cancel")
            for mode in (("tight", "roomy") if scenario == "natural" else ("roomy",))
            for arm in "BC"
        ]
    elif gate == "tp1":
        jobs = [dict(arm=a, tp=1, eager=e) for e in (True, False) for a in "DUA"]
    else:
        jobs = [dict(arm="C", tp=2)]
    jobs = [dict(gate=gate, budget="memory", **j) for j in jobs]
    plan = dict(
        candidate=HEAD,
        base=BASE,
        devices=devices,
        jobs=jobs,
        argv=[service_args(j, 18888, opt) for j in jobs],
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    import hashlib

    from analysis import compare_gate
    from preflight import run as preflight

    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = out / f"preflight-{time.time_ns()}"
        env.mkdir()
        preflight(env, devices)
        # Refuse mixed configurations and hardware on resume.
        plan["node"] = subprocess.check_output(
            ["nvidia-smi", "-i", args.gpus, "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip()
        path = out / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("incompatible resume directory")
        path.write_text(json.dumps(plan, indent=2))
        results = []
        for i, job in enumerate(jobs):
            case = out / f"{i:02d}-{job['arm']}-{job.get('kind', 'default')}"
            case.mkdir(exist_ok=True)
            marker = case / "completed.json"
            if marker.exists():
                info = json.loads(marker.read_text())
                attempt = case / info["attempt"]
                for name, digest in info["sha256"].items():
                    with (attempt / name).open("rb") as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    if actual != digest:
                        raise ValueError(f"damaged evidence {attempt / name}")
            else:
                attempt = case / str(time.time_ns())
                attempt.mkdir()
                (attempt / "job.json").write_text(
                    json.dumps(dict(job=job, options=vars(opt)), default=str)
                )
                # Historical runner launches its child via its own KIT path.
                if execute_child(
                    attempt,
                    opt,
                    (opt.startup_timeout + opt.test_timeout + 180)
                    * (2 if gate == "fail-stop" else 1),
                ):
                    raise RuntimeError(f"failed {attempt}; inspect driver.log")
                hashes = {}
                for file in sorted(attempt.rglob("*")):
                    if file.is_file() and not file.is_symlink():
                        with file.open("rb") as stream:
                            hashes[str(file.relative_to(attempt))] = hashlib.file_digest(
                                stream, "sha256"
                            ).hexdigest()
                marker.write_text(json.dumps(dict(attempt=attempt.name, sha256=hashes)))
            results.append((job, attempt / "service/case"))
        if gate == "final-lifecycle":
            from matched_recovery import compare
            from verify_trace import cancellation, cancellation_reuse, natural

            reports = []
            failures = []
            for j, data in results:
                report = natural(data) if j["scenario"] == "natural" else cancellation(data)
                if j["scenario"] == "async-cancel":
                    report["reuse"] = cancellation_reuse(data, report)
                reports.append(dict(job=j, report=report))
                (out / "lifecycle-observations.json").write_text(json.dumps(reports, indent=2))
                if j["scenario"] == "natural":
                    hit = any(v["committed"] for v in report["victims"])
                    if hit != (j["pool"] == "tight"):
                        failures.append((j, "wrong preemption coverage"))
                    if (
                        hit
                        and j["arm"] == "C"
                        and not any(v["post_history_replays"] for v in report["victims"])
                    ):
                        failures.append((j, "missing subsequent padded replay"))
                else:
                    if not all(r["reuse"] for r in report["reuse"]):
                        failures.append((j, "no observed victim-slot or page reuse on every rank"))
                    if not report["delivery_audited"]:
                        failures.append((j, "output delivery audit missing"))
                    if report["release"].get("placeholders") != 0:
                        failures.append((j, "output reservation not zero at release"))
            pairs = {}
            for job, data in results:
                pairs.setdefault((job["scenario"], job["pool"]), {})[job["arm"]] = data
            for (kind, pool), pair in pairs.items():
                left, right = pair["B"], pair["C"]
                if kind == "natural":
                    comparison = compare(left, right, "Recovery")
                    (out / f"matched-{pool}.json").write_text(json.dumps(comparison, indent=2))
                    if not comparison or any(
                        not r["matched_equal"] or r["different"] or r["missing"] for r in comparison
                    ):
                        failures.append((pool, "missing or different matched recovery states"))
                else:

                    def end(data):
                        obs = cancellation(data)
                        return [
                            obs["submit"]["op"],
                            [[s[0].rsplit("-", 1)[0], *s[1:]] for s in obs["submit"]["spans"]],
                            json.loads((data / "cancel_outputs.jsonl").read_text()),
                            json.loads((data / "reuse_outputs.jsonl").read_text()),
                        ]

                    state = compare(left, right, "AfterReuse")
                    (out / "matched-after-reuse.json").write_text(json.dumps(state, indent=2))
                    if not state or any(
                        not r["matched_equal"] or r["different"] or r["missing"] or r["unmatched"]
                        for r in state
                    ):
                        failures.append(
                            (kind, "incomplete or different post-reuse fixed-history states")
                        )
                    if end(left) != end(right):
                        failures.append((kind, "B/C cancellation boundary or output mismatch"))
            (out / "lifecycle-assertions.json").write_text(
                json.dumps(dict(failures=failures), indent=2)
            )
            if failures:
                raise ValueError("lifecycle assertions failed; see lifecycle-assertions.json")
            return
        if gate != "fail-stop":
            compare_gate(gate, results, out)


if __name__ == "__main__":
    main()
