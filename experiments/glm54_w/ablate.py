"""Prepare immutable ablations and run only the requested arms on an idle device host."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report, host, measure, plan, v3_memory
from experiments.glm54_w.profile_host import IMAGE, MOUNT

ROOT = Path(__file__).resolve().parents[2]
CORE_TREE = "ddf7c60b5b368da2b49600c75cbd539dd411e0af"
P10_CORE_TREE = "b16413570cb76ad9b03016a3108eb89e2dd3a9af"  # upstream #285 (df36e14)
P15_CORE_TREE = "ffdcb9f7062bc9f6e4a71d90214b1d1c15ba3d64"  # #325 at 00acbe9
V2_CORE_TREE = "0f63e9f666cb29cdd8b13ea3f60eae0243f8d185"  # #315 at ee5875a


def git(*args):
    return sp.check_output(["git", "-C", str(ROOT), *args], timeout=240, text=True).strip()


def fetch_products(pins):
    """Resolve all sources before the first weight load, including in a shallow clone."""
    missing = [
        p
        for p in pins
        if sp.call(["git", "-C", str(ROOT), "cat-file", "-e", p + "^{commit}"], stderr=sp.DEVNULL)
    ]
    if missing:
        git("fetch", "--no-tags", "--depth=1", "origin", *missing)
    v2 = {ap.PINS[t] for t in (*ap.select("v2"), *ap.MEMORY_TOPICS)}
    for pin in pins:
        expected = V2_CORE_TREE if pin in v2 else CORE_TREE
        if pin in (ap.P10_PIN, ap.P11_PIN, ap.P13_PIN):
            expected = P10_CORE_TREE
        if pin == ap.P15_PIN:
            expected = P15_CORE_TREE
        host.check(git("rev-parse", pin + ":vllm_rlt/core") == expected, "unexpected_core_tree")


def materialize(root, sha):
    """Use a detached source archive so runtime files never dirty the harness."""
    repo = root / "repo"
    repo.mkdir(parents=True)
    archive = root / "product.tar"
    git("archive", "--format=tar", "-o", str(archive), sha)
    sp.run(["tar", "-xf", archive, "-C", repo], check=True, timeout=240)
    archive.unlink()
    shutil.copytree(
        ROOT / "experiments",
        root / "tools/experiments",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def prepare(work, topics, waves, *, isolated=False):
    fetch_products(sorted({ap.revision(t, a) for t in topics for a in ap.TOPICS[t].arms}))
    manifest = dict(
        harness=git("rev-parse", "HEAD"),
        waves=waves,
        experiments=[ap.describe(t, isolated) for t in topics],
    )
    measure.write(work / "manifest.json", manifest)
    for topic in topics:
        for name, arms in ap.sessions(topic, isolated).items():
            root = work / topic / name
            sha = ap.revision(topic, arms[0])
            materialize(root, sha)
            folder = root / "run/rlt_tp8"
            (folder / "ascend").mkdir(parents=True)
            measure.write(
                folder / "job.json", dict(topic=topic, arm=name, waves=waves, sha=sha, sizes=None)
            )
            print("READY", topic, name, sha, *arms)


def tensors(cid, root, topic):
    repo = MOUNT[1] / (root / "repo").relative_to(MOUNT[0])
    cmd = [
        "docker",
        "exec",
        "-w",
        str(repo),
        "-e",
        "ASCEND_RT_VISIBLE_DEVICES=0",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        cid,
        "python3",
    ]
    if topic == "anchors":
        return [*cmd, "-m", "benchmarks.glm_anchor_reuse", "--device", "npu:0"]
    return [
        *cmd,
        "-c",
        "import json, torch_npu\nfrom benchmarks.glm_core_pair import check\n"
        "for s in [(1,1),(3,5),(16,16)]: print(json.dumps(check('npu:0',s)),flush=True)",
    ]


def tensor_results(topic, folder):
    keys = (
        ("scope", "separate_calls", "paired_calls", "checked_anchors", "rows")
        if topic == "cdb"
        else ("rows", "groups", "poison", "per_span_us", "retained_us")
    )
    values = []
    for line in (folder / "engine.log").read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.keys() >= set(keys):
            values.append({k: row[k] for k in keys})
    if topic == "cdb":
        ok = [r["rows"] for r in values] == [[1, 1], [3, 5], [16, 16]] and all(
            (r["scope"], r["separate_calls"], r["paired_calls"], r["checked_anchors"])
            == ("synthetic", 56, 28, 7)
            for r in values
        )
    else:
        ok = [r["rows"] for r in values] == [1, 3, 8, 32] and all(
            r["poison"] == "PASS" and r["groups"] == 7 for r in values
        )
    return dict(scope="synthetic", checked=ok, rows=values)


def run_session(args, identity, root, job):
    cid = identity[0]
    folder = root / "run/rlt_tp8"
    topic, arm = job["topic"], job["arm"]
    is_tensor = arm in ("poison", "synthetic")
    cmd = (
        tensors(cid, root, topic)
        if is_tensor
        else host.command(args, cid, "rlt_tp8", root=root / "repo")
    )
    host.check(host.container(args) == identity, "container_changed")
    before, _ = host.idle(cid)
    host.check(before, "busy_or_ports_in_use")
    print("BEGIN", topic, arm)
    start = time.monotonic()
    try:
        sampling = {"sample_s": v3_memory.SAMPLE_S} if topic in ap.MEMORY_TOPICS else {}
        rc, peak = host.supervise(cmd, folder, **sampling)
    finally:
        release, after = host.release(args, identity, before)
        print("RELEASE=" + release, "HBM_MIB", after)
    if is_tensor:
        data = tensor_results(topic, folder)
        job.update(synthetic=data, status="COLLECTED" if data["checked"] else "REVIEW")
    else:
        job.update(host.progress(folder))
    if rc:
        job["status"] = "STOPPED" if rc == 3 else "FAIL"
    job.update(
        exit=rc,
        release=release,
        sampled_peak_mib=peak,
        elapsed_s=round(time.monotonic() - start, 2),
    )
    if topic in ap.MEMORY_TOPICS:
        try:
            layouts = ap.phase3_layouts() if topic == "routes" else None
            job["hbm"] = v3_memory.summarize(folder, job, layouts=layouts)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
            job["hbm"] = dict(status="REVIEW", error=type(exc).__name__)
        print(ap.TOPICS[topic].group.upper() + "_HBM", topic, json.dumps(job["hbm"]))
    print("END", topic, arm, job.get("status"), "EXIT", rc)
    return job


def calibrated(control):
    config = (control.get("calibration") or {}).get("compilation_config", {})
    sizes = config.get("decode_cudagraph_capture_request_sizes")
    if not ap.valid_sizes(sizes):
        return None, "NO_CALIBRATION"
    return sizes, "UNCHANGED_PLAN" if sizes == plan.SIZES else None


def feedback_text(result):
    """Keep per-case metrics even if detailed per-wave diagnostics exceed the budget."""

    def encode():
        return json.dumps(result, separators=(",", ":"), allow_nan=False)

    text = encode()
    if len(text) >= host.FEEDBACK_LIMIT and result.get("topic") in ap.MOE_TOPICS:
        result["detail"] = "Per-bucket MoE routes remain in summary.json"
        for arm in result["arms"].values():
            for case in arm["cases"].values():
                case.pop("hits", None)
        text = encode()
    if len(text) >= host.FEEDBACK_LIMIT and result.get("topic") in ap.CAPACITY_TOPICS:
        result["detail"] = "Switch layouts, histograms and score details remain in summary.json"
        for arm in result["arms"].values():
            if "switch" in arm:
                arm["switch"] = {k: v for k, v in arm["switch"].items() if k != "allowed"}
            for point in arm.get("cases", {}).values():
                if result["topic"] in ap.BUDGET_TOPICS:
                    point.pop("cohorts", None)
                    point.pop("pw_groups", None)
                else:
                    point.pop("miss", None)
        for pair in result["pairs"]:
            for case in pair["cases"].values():
                case.get("probe", {}).pop("cross", None)
        text = encode()
        if len(text) >= host.FEEDBACK_LIMIT and result["topic"] in ap.WINDOW_TOPICS:
            # Preserve ITL, scheduler proof and observed padding in all 25 rows.
            for arm in result["arms"].values():
                for point in arm.get("cases", {}).values():
                    for key in ("miss", "max_live", "eager_groups", "full_hits"):
                        point.pop(key, None)
            text = encode()
        if len(text) >= host.FEEDBACK_LIMIT and result["topic"] == "adaptive":
            # All absolute values stay available. Drop derived cross-comparisons first.
            result["pairs"] = [pair for pair in result["pairs"] if pair["a"] == "baseline"]
            text = encode()
        if len(text) >= host.FEEDBACK_LIMIT:
            optional = (
                ("pw_by_size", "max_live", "miss")
                if result["topic"] in ("adaptive", *ap.WINDOW_TOPICS)
                else ("core1", "itl_ms", "event_gap_ms", "hot")
            )
            for arm in result["arms"].values():
                for point in arm.get("cases", {}).values():
                    for key in optional:
                        point.pop(key, None)
            text = encode()
    if len(text) >= host.FEEDBACK_LIMIT and result.get("topic") == "routes":
        for case in result["cases"].values():
            case.pop("top_shapes", None)
        result["detail"] = "See local summary.json for query lengths"
        text = encode()
    if len(text) >= host.FEEDBACK_LIMIT and result.get("topic") in ap.V3:
        result["detail"] = "Full histograms and intervals are in local summary.json"
        for pair in result["pairs"]:
            for case in pair["cases"].values():
                for side in ("a", "b"):
                    data = case.get(side, {})
                    data.pop("routes", None)
                    for wave in data.get("stream_gaps", []):
                        wave.pop("across_arrival_ms", None)
                        for key in ("itl_ms", "event_gap_ms"):
                            if key in wave:
                                wave[key] = {k: wave[key][k] for k in ("p99", "max")}
        text = encode()
    if len(text) >= host.FEEDBACK_LIMIT:
        raise ValueError("feedback too large")
    return text


def save(folder, jobs):
    measure.write(folder / "summary.json", jobs)
    write_feedback(folder, jobs)


def write_feedback(folder, jobs):
    """Rebuild the small handoff without writing the source summary."""
    try:
        if folder.name in ("p13", "p15"):
            from experiments.glm54_w import moe_report

            result = moe_report.summarize(jobs)
        else:
            result = ablation_report.summarize(folder.name, jobs)
        text = feedback_text(result)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as err:
        print("REPORT_REVIEW", folder.name, type(err).__name__, file=sys.stderr)
        result = dict(topic=folder.name, status="REVIEW", error=type(err).__name__)
        if folder.name in ap.MEMORY_TOPICS:
            result["unpaired"] = ablation_report.unpaired_metrics(folder.name, jobs)
        text = json.dumps(result, separators=(",", ":"))
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    (folder / "feedback.json").write_text(text + "\n")
    if folder.name == "routes":
        print("ROUTES=" + result["status"])
    if folder.name == "reuse":
        print("REUSE=" + result["status"])
    if folder.name in ap.CAPACITY_TOPICS:
        print("CAPACITY=" + result["status"])
    print("FEEDBACK=" + str(folder / "feedback.json"))
    return result.get("status") != "REVIEW"


def rebuild(work, topics, output):
    """A partial archive should still yield reports for every readable topic."""
    complete = True
    for topic in topics:
        try:
            raw = (work / topic / "summary.json").read_bytes()
            print("SUMMARY_SHA256", topic, hashlib.sha256(raw).hexdigest())
            if not write_feedback(output / topic, json.loads(raw)):
                complete = False
        except (OSError, ValueError) as exc:
            print("REPORT_REVIEW", topic, type(exc).__name__, file=sys.stderr)
            complete = False
    return 0 if complete else 2


def execute(work, topics, *, isolated=False):
    args = SimpleNamespace(
        plan="ablation",
        image=IMAGE,
        container="glm54",
        mount=MOUNT,
        model=Path("/models/GLM-5.4-Flash"),
        sharegpt=Path(
            os.environ.get("RLT_SHAREGPT_PATH", MOUNT[0] / "glm54_work/data/sharegpt-seed0.json")
        ).resolve(),
    )
    if topics != ["cdb"]:
        host.check(MOUNT[0] in args.sharegpt.parents, "sharegpt_mount")
        if (
            topics in (["reuse"], ["pw_profile"], ["p12"], ["p13"], ["p15"])
            and not args.sharegpt.exists()
        ):
            print("INPUTS=synthetic_fixed (no local ShareGPT)")
        else:
            host.check(
                len(host.read_sharegpt(args.sharegpt, plan.DIGEST)) == plan.CORPUS_SIZE, "sharegpt"
            )
    identity = host.container(args)
    if len(topics) == 1 and topics[0] in ap.MOE_TOPICS:
        from experiments.glm54_w import moe_host

        return moe_host.execute(work, args, identity, topic=topics[0])
    loads = 0
    for topic in topics:
        jobs = {}
        for arm in ap.sessions(topic, isolated):
            if (work / "STOP").exists():
                return 3
            root = work / topic / arm
            path = root / "run/rlt_tp8/job.json"
            job = json.loads(path.read_bytes())
            if topic == "buckets" and arm == "active":
                job["sizes"], skip = calibrated(jobs["control"])
                if skip:
                    print("SKIP", topic, arm, skip)
                    jobs[arm] = dict(status=skip)
                    save(root.parent, jobs)
                    continue
                measure.write(path, job)
            jobs[arm] = run_session(args, identity, root, job)
            save(root.parent, jobs)
            loads += job.get("engine_loads", 0)
            if job["release"] != "PASS" or job["exit"]:
                return job["exit"] or 1
            if topic in ("pw_profile", "p12"):
                if topic == "p12":
                    from experiments.glm54_w import p12_report as exporter
                else:
                    from experiments.glm54_w import v71_report as exporter

                # The normal benchmark and its handoff are already durable.
                before, _ = host.idle(identity[0])
                host.check(before and host.container(args) == identity, "busy_or_changed")
                try:
                    status = exporter.export(identity[0], root, job)
                except exporter.ERRORS as exc:
                    status = "REVIEW"
                    print("EXPORT_REVIEW", type(exc).__name__)
                finally:
                    release, final = host.release(args, identity, before)
                    print("POST_EXPORT_RELEASE=" + release, "HBM_MIB", final)
                print("PROFILE_RESULT=" + status)
                if release != "PASS" or status == "STOPPED":
                    return 3 if status == "STOPPED" else 1
    if tuple(topics) == ap.P0:
        print(f"P0_DONE ENGINE_LOADS={loads}")
    if topics == ["reuse"]:
        print(f"REUSE_DONE ENGINE_LOADS={loads}")
    if topics == ap.select("v2"):
        print(f"V2_DONE ENGINE_LOADS={loads}")
    if tuple(topics) == ap.V3:
        print(f"V3_DONE ENGINE_LOADS={loads}")
    if topics == ["routes"]:
        print(f"V4_DONE ENGINE_LOADS={loads}")
    if len(topics) == 1 and topics[0] in ap.CAPACITY_TOPICS:
        print(f"{ap.TOPICS[topics[0]].group.upper()}_DONE ENGINE_LOADS={loads}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "prepare", "run", "report"))
    parser.add_argument("target", nargs="?", choices=("p0", *ap.GROUPS, *ap.TOPICS))
    parser.add_argument("--isolated", action="store_true", help="Use a fresh engine per arm")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Write offline reports outside WORK")
    parser.add_argument("--waves", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    if args.output_dir and args.action != "report":
        parser.error("--output-dir requires report")
    if args.action == "list":
        for topic in ap.select(args.target) if args.target else ap.TOPICS:
            print(json.dumps(ap.describe(topic, args.isolated)))
        return 0
    if not args.work or not args.target:
        parser.error("specify target and --work")
    topics = ap.select(args.target)
    if any(t in ap.MOE_TOPICS for t in topics) and args.waves != 1:
        parser.error("MoE experiments compare one timed wave per point")
    if topics == ["p12"] and args.waves != 1:
        parser.error("P12 compares one timed wave per point")
    work = args.work.resolve()
    if args.action == "report":
        return rebuild(work, topics, args.output_dir or work)
    work.mkdir(exist_ok=True, mode=0o700)
    if args.action == "prepare":
        prepare(work, topics, args.waves, isolated=args.isolated)
        return 0
    host.check(
        work.parent == MOUNT[0] / "glm54_work" and not work.stat().st_mode & 0o077, "work_directory"
    )
    lock = os.open(work.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(work, topics, args.waves, isolated=args.isolated)
        return execute(work, topics, isolated=args.isolated)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
