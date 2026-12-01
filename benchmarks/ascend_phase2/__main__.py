"""Run or rebuild the frozen Ascend integration acceptance dossier."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.ascend_phase2.checks import host_checks
from benchmarks.ascend_phase2.plan import BASE, CATEGORIES, FINAL, SECTIONS, UPSTREAM, jobs
from benchmarks.ascend_phase2.regression import regression_check
from benchmarks.ascend_phase2.report import generate, status
from benchmarks.incremental_prefix_hash import git, save

ROOT = Path(__file__).resolve().parents[2]


def env_manifest(base, mode):
    upstream = git(base, "rev-parse", "HEAD") if base else BASE
    core = git(ROOT, "rev-parse", "HEAD:vllm_rlt")
    if upstream != BASE or core != git(ROOT, "rev-parse", FINAL + ":vllm_rlt"):
        raise ValueError("incorrect frozen source tree")
    return dict(
        mode=mode,
        host=platform.node(),
        python=sys.version,
        argv=sys.argv,
        community=UPSTREAM,
        upstream_merge_base=git(ROOT, "merge-base", FINAL, BASE),
        revisions=dict(upstream=upstream, candidate=FINAL, harness=git(ROOT, "rev-parse", "HEAD")),
        runtime_tree=core,
        script_digests={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "benchmarks/ascend_phase2").glob("*.py"))
        },
    )


def npu(args, out, m):
    from benchmarks.ascend_prefix_resident_capacity import fingerprint
    from benchmarks.ascend_w1_host import cpu_partitions

    if not args.checkpoint or not args.checkpoint.is_dir() or not args.candidate:
        raise ValueError("provide local checkpoint and candidate checkout")
    candidate = args.candidate.resolve()
    base = args.baseline.resolve()
    if git(candidate, "rev-parse", "HEAD") != FINAL:
        raise ValueError("candidate must be exactly 7bf4733")
    for repo in (base, candidate, ROOT):
        if git(repo, "status", "--porcelain", "--", "vllm_rlt", "benchmarks", "tests"):
            raise ValueError(f"uncommitted measured source in {repo}")
    cards = args.cards.split(",")
    if len(cards) != len(set(cards)) or not all(c.isdecimal() for c in cards) or len(cards) > 8:
        raise ValueError("supply 1–8 distinct physical IDs")
    placement, groups = cpu_partitions(os.sched_getaffinity(0))
    plan = jobs(args.sections)
    for j in plan:
        i = j["slot"] % len(cards)
        j.update(
            card=cards[i],
            affinity=sorted(os.sched_getaffinity(0)) if len(cards) == 1 else groups[i],
        )
    m.update(
        jobs=plan,
        sections=args.sections,
        checkpoint=str(args.checkpoint.resolve()),
        weights=fingerprint(args.checkpoint),
        hf_snapshot=str(args.hf_snapshot.resolve()) if args.hf_snapshot else None,
        cuda_visibility=os.getenv("CUDA_VISIBLE_DEVICES"),
        cpu_placement=placement,
        timeout_per_worker_s=args.timeout,
        regression_threshold_pct=args.regression_pct,
    )
    save(out / "manifest.json", m)

    def lane(card, tasks):
        for j in tasks:
            if j["card"] != card:
                continue
            repo = base if j["arm"] == "A" else candidate
            env = dict(
                os.environ,
                PYTHONPATH=str(repo),
                ASCEND_RT_VISIBLE_DEVICES=card,
                VLLM_RLT_OURO_CHECKPOINT=m["checkpoint"],
            )
            name = j["name"]
            affinity = ",".join(map(str, j["affinity"]))
            prefix = ["taskset", "-c", affinity]
            if j["kind"] == "npu-tests":
                env["VLLM_RLT_ASCEND_RESULTS"] = str(out / (name + "-artifacts"))
                data = regression_check(
                    repo,
                    out,
                    name,
                    prefix + [sys.executable, "-m", "pytest", "-q", "-m", "npu", "--run-npu"],
                    env,
                    timeout=args.timeout,
                )
                save(out / (name + ".json"), dict(job=j, status=data["status"], data=data))
                continue
            cmd = prefix + [
                sys.executable,
                str(ROOT / "benchmarks/ascend_phase2/worker.py"),
                str(out),
                json.dumps(j),
            ]
            try:
                with (out / (name + ".log")).open("w") as log:
                    p = subprocess.run(
                        cmd,
                        cwd=repo,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                    )
                if p.returncode:
                    msg = (out / (name + ".log")).read_text(errors="replace")[-3000:]
                    env_error = "out of memory" in msg.lower() or "ModuleNotFoundError" in msg
                    save(
                        out / (name + ".json"),
                        dict(job=j, status="INCOMPLETE" if env_error else "FAIL", reason=msg),
                    )
            except subprocess.TimeoutExpired:
                save(
                    out / (name + ".json"),
                    dict(job=j, status="INCOMPLETE", reason="worker timeout"),
                )

    # Keep numerical and mechanism probes out of the timing phase.
    with ThreadPoolExecutor(max_workers=len(cards)) as executor:
        for timed in (True, False):
            batch = [j for j in plan if (j["kind"] == "time") == timed]
            for f in [executor.submit(lane, card, batch) for card in cards]:
                f.result()


def combine(out, roots):
    reports = []
    for root in roots:
        m = json.loads((root / "manifest.json").read_text())
        r = generate(root, m.get("regression_threshold_pct", 5))
        reports.append(
            dict(
                path=str(root),
                mode=m["mode"],
                host=m["host"],
                status=r["scope_status"],
                revisions=m["revisions"],
                categories=r["categories"],
                weights=m.get("weights"),
                sections=m.get("sections", []),
                chips=sorted(
                    {
                        x["identity"]["chip"]
                        for j in m.get("jobs", [])
                        if (p := root / (j["name"] + ".json")).exists()
                        and "identity" in (x := json.loads(p.read_text()))
                    }
                ),
            )
        )
    issues = []
    if (
        len(
            {
                (r["revisions"]["harness"], r["revisions"]["candidate"], r["revisions"]["upstream"])
                for r in reports
            }
        )
        != 1
    ):
        issues.append("mixed revisions")
    if len({json.dumps(r["weights"], sort_keys=True) for r in reports if r["mode"] == "npu"}) > 1:
        issues.append("different model weights")
    for chip in ("910B3", "910B4"):
        covered = {
            s for r in reports if any(chip in c.upper() for c in r["chips"]) for s in r["sections"]
        }
        if set(SECTIONS) - covered:
            issues.append(f"{chip} missing {sorted(set(SECTIONS) - covered)}")
    if not any(r["mode"] == "cpu" for r in reports):
        issues.append("missing CPU run")
    if not any(r["mode"] == "cuda" for r in reports):
        issues.append("CUDA availability unreported")
    result = dict(
        status=status([r["status"] for r in reports] + (["INCOMPLETE"] if issues else [])),
        issues=issues,
        runs=reports,
    )
    save(out / "summary.json", result)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host", "mode", "status", "report"])
        w.writerows([r["host"], r["mode"], r["status"], r["path"]] for r in reports)
    (out / "REPORT.md").write_text(
        "# Phase 2 combined acceptance\n\n"
        + result["status"]
        + "\n\n"
        + "\n".join(f"- {r['host']} {r['mode']} {r['status']} ({r['path']})" for r in reports)
        + "\n\n"
        + "\n".join(issues)
        + "\n"
    )
    return result["status"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "cpu", "cuda", "npu", "report", "combine"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--hf-snapshot", type=Path)
    p.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    p.add_argument("--sections", choices=SECTIONS, nargs="+", default=list(SECTIONS))
    p.add_argument("--inputs", type=Path, nargs="+")
    p.add_argument("--timeout", type=int, default=7200, help="seconds per NPU process")
    p.add_argument("--regression-pct", type=float, default=5)
    args = p.parse_args()
    out = args.out.resolve()
    if args.mode == "report":
        m = json.loads((out / "manifest.json").read_text())
        print(generate(out, m.get("regression_threshold_pct", 5))["scope_status"])
        return
    if args.mode not in ("plan", "combine") and not args.baseline:
        p.error("provide a local --baseline at 4821d47")
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "combine":
        if not args.inputs:
            p.error("provide --inputs")
        verdict = combine(out, args.inputs)
    else:
        m = env_manifest(args.baseline, args.mode)
        if args.mode == "plan":
            save(out / "plan.json", dict(**m, jobs=jobs(args.sections), inventory=CATEGORIES))
            return
        save(out / "manifest.json", m)
        if args.mode == "npu":
            npu(args, out, m)
        else:
            host_checks(ROOT, args.baseline.resolve(), out, args.mode)
        verdict = generate(out, args.regression_pct)["scope_status"]
    print(out / "REPORT.md", verdict)
    if verdict not in ("PASS", "SKIP"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
