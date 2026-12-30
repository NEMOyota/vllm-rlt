"""Launch P14 independently or before P13. P15 accepts only recorded candidates."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import (
    ablate,
    hccl_bench,
    host,
    measure,
    moe_host,
    npu_inventory,
    plan,
    report,
)
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w.profile_host import IMAGE, MOUNT, inside

RANKS = npu_inventory.DEVICE_COUNT
WIDTHS = sorted({*plan.SIZES, *ap.capture_sizes("p13"), ap.PW_BUDGET})
HCCL = {f"{mode.lower()}{mib}": (mode, mib) for mode in ("AIV", "HOST") for mib in (1024, 512, 256)}
BASELINE = next(name for name, spec in HCCL.items() if spec == moe_host.DEFAULT)
KEYS = [f"{op}/{n}" for op in hccl_bench.OPS for n in WIDTHS if op == "all_reduce" or not n % RANKS]


def hidden_size(path):
    obj = json.loads(path.read_bytes())
    width = obj.get("text_config", obj).get("hidden_size")
    if type(width) is not int or width <= 0:
        raise ValueError("missing hidden_size")
    return width


def reduce_ranks(rows, spec, hidden):
    # A collective is gated by its slowest participant. Reduce aligned iterations
    # over ranks first, then compute percentiles. Never pool rank samples.
    if sorted(row["rank"] for row in rows) != list(range(RANKS)) or any(
        (r["mode"], r["mib"]) != spec or r["hidden"] != hidden for r in rows
    ):
        raise ValueError("rank_or_config_mismatch")
    results, gaps = {}, []
    for key in KEYS:
        sample = [r["data"].get(key, {}) for r in rows]
        if not all(
            s.get("checked") is True
            and len(s.get("us", [])) == hccl_bench.SAMPLES
            and all(math.isfinite(t) and t > 0 for t in s["us"])
            for s in sample
        ):
            gaps.append(key)
            continue
        times = [max(values) for values in zip(*(s["us"] for s in sample))]
        results[key] = [round(report.percentile(times, p), 2) for p in (0.5, 0.95)]
    return dict(
        status="REVIEW" if gaps else "COLLECTED",
        gaps=gaps,
        us=results,
        min_free_mib=min((r["free_mib"] for r in rows), default=None)
        if all("free_mib" in r for r in rows)
        else None,
    )


def command(cid, folder, spec):
    mode, mib = spec
    # FileStore is private to this child group. No fixed TCP rendezvous port.
    env = dict(
        W_RUN=str(inside(folder)),
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, range(RANKS))),
        HCCL_BUFFSIZE=mib,
        HCCL_OP_EXPANSION_MODE=mode,
        HCCL_EXEC_TIMEOUT=120,
        HCCL_CONNECT_TIMEOUT=120,
        OMP_NUM_THREADS=1,
        ASCEND_PROCESS_LOG_PATH=inside(folder / "ascend"),
    )
    cmd = ["docker", "exec", "-w", str(inside(folder))]
    for k, v in env.items():
        cmd.extend(["-e", f"{k}={v}"])
    return [
        *cmd,
        cid,
        "timeout",
        "--kill-after=30s",
        "480s",
        "python3",
        "-B",
        "-u",
        "hccl_bench.py",
    ]


def p14(work, args, identity):
    root = work / "p14"
    root.mkdir()
    hidden = hidden_size(MOUNT[0] / args.model.relative_to(MOUNT[1]) / "config.json")
    result = dict(
        topic="p14",
        harness=ablate.git("rev-parse", "HEAD"),
        status="REVIEW",
        ranks=RANKS,
        hidden=hidden,
        widths=WIDTHS,
        dtype="bf16",
        samples=hccl_bench.SAMPLES,
        metric="max_rank_wall_us_p50_p95",
        cases={},
    )
    for name, spec in HCCL.items():
        if (work / "STOP").exists():
            return 3
        folder = root / name
        (folder / "ascend").mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("hccl_bench.py"), folder / "hccl_bench.py")
        measure.write(folder / "job.json", dict(hidden=hidden, widths=WIDTHS, ranks=RANKS))
        cid = identity[0]
        before, _ = host.idle(cid)
        host.check(before and host.container(args) == identity, "busy_or_changed")
        print("HCCL_BEGIN", name)
        try:
            rc, peak = host.supervise(command(cid, folder, spec), folder, sample_s=2)
        finally:
            release, final = host.release(args, identity, before)
            print("RELEASE=" + release, "HBM_MIB", final)
        try:
            rows = [json.loads((folder / f"rank{i}.json").read_bytes()) for i in range(RANKS)]
            case = reduce_ranks(rows, spec, hidden)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            case = dict(status="REVIEW", gap=type(exc).__name__)
        case.update(exit=rc, release=release, sampled_peak_mib=max(peak, default=None), config=spec)
        if rc or release != "PASS":
            case["status"] = "REVIEW"
        result["cases"][name] = case
        measure.write(root / "feedback.json", result)
        print("HCCL_END", name, case["status"], "exit", rc)
        if release != "PASS" or rc in (124, 137, 139):
            return rc or 1
    if all(row["status"] == "COLLECTED" for row in result["cases"].values()):
        result["status"] = "COLLECTED"
    measure.write(root / "feedback.json", result)
    print("P14_DONE ENGINE_LOADS=0", result["status"])
    return 0


def select(bench, micro, treatment, choice, hidden):
    """Explicit P15 pairing. A microbenchmark win alone cannot choose serving defaults."""
    host.check(
        treatment in ap.TOPICS["p13"].arms and choice in HCCL and choice != BASELINE, "candidate"
    )
    host.check(
        bench["product"] == ap.P13_PIN and micro["hidden"] == hidden and micro["ranks"] == RANKS,
        "revision_or_shape",
    )
    arm = bench["arms"].get(treatment, {})
    host.check(
        arm.get("release") == "PASS"
        and arm.get("exit") == 0
        and arm.get("loads") == 1
        and arm.get("hbm", {}).get("status") == "NO_OOM_OBSERVED"
        and tuple(arm.get("hccl", ())) == moe_host.DEFAULT,
        "p13_incomplete",
    )
    host.check(any(c["activation"] == "verified" for c in arm["cases"].values()), "no_activation")
    for name in (BASELINE, choice):
        c = micro["cases"].get(name, {})
        host.check(
            c.get("status") == "COLLECTED"
            and c.get("release") == "PASS"
            and c.get("exit") == 0
            and tuple(c.get("config", ())) == HCCL[name]
            and set(c.get("us", {})) == set(KEYS),
            "p14_incomplete",
        )
    return dict(treatment=treatment, hccl=HCCL[choice])


def p15(work, args, identity):
    source = Path(os.environ["P13_WORK"])
    tuning = Path(os.environ.get("P14_WORK", str(source)))
    bench = json.loads((source / "p13/feedback.json").read_bytes())
    micro = json.loads((tuning / "p14/feedback.json").read_bytes())
    joint = select(
        bench,
        micro,
        os.environ["P13_ARM"],
        os.environ["P14_CASE"],
        hidden_size(MOUNT[0] / args.model.relative_to(MOUNT[1]) / "config.json"),
    )
    ablate.fetch_products([ap.P13_PIN])
    measure.write(
        work / "manifest.json",
        dict(joint=joint, product=ap.P13_PIN, harness=ablate.git("rev-parse", "HEAD")),
    )
    for arm in ("control", "candidate"):
        root = work / "p15" / arm
        ablate.materialize(root, ap.P13_PIN)
        folder = root / "run/rlt_tp8"
        (folder / "ascend").mkdir(parents=True)
        measure.write(
            folder / "job.json", dict(topic="p13", arm=arm, sha=ap.P13_PIN, waves=1, sizes=None)
        )
    return moe_host.execute(work, args, identity, joint=joint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "run"))
    parser.add_argument("target", choices=("p14", "p15-pair", "pr2-moe"))
    parser.add_argument("--waves", type=int, choices=(1,), default=1)
    parser.add_argument("--work", type=Path)
    cli = parser.parse_args()
    if cli.target == "p15-pair":
        host.check(
            all(os.getenv(k) for k in ("P13_WORK", "P13_ARM", "P14_CASE")),
            "p15_sources_and_candidate",
        )
    if cli.action == "list":
        print(cli.target, "P14", list(HCCL), "P13", ap.describe("p13")["sessions"])
        return 0
    work = cli.work.resolve()
    host.check(
        work.parent == MOUNT[0] / "glm54_work" and not work.stat().st_mode & 0o077, "work_directory"
    )
    args = SimpleNamespace(
        container="glm54",
        mount=MOUNT,
        image=IMAGE,
        plan="ablation",
        model=Path("/models/GLM-5.4-Flash"),
        sharegpt=Path(os.environ["RLT_SHAREGPT_PATH"]).resolve(),
    )
    host.check(MOUNT[0] in args.sharegpt.parents, "sharegpt_mount")
    lock = os.open(work.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = host.container(args)
        if cli.target == "p15-pair":
            return p15(work, args, identity)
        if cli.target == "pr2-moe":
            ablate.prepare(work, ["p13"], 1)
        rc = p14(work, args, identity)
        if rc or cli.target == "p14":
            return rc
        host.check(host.container(args) == identity, "container_changed")
        return moe_host.execute(work, args, identity)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
