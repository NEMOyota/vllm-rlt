"""W4 with four output tokens and a fixed pool. Two paired timings and one count pass per arm."""

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PLAN = (("r1", "time", "AB"), ("r2", "time", "BA"), ("audit", "counts", "AB"))


def cpu_ticks(cpus):
    # Linux /proc/stat includes guest time in user/nice. Use only the first eight columns.
    total = idle = 0
    for line in Path("/proc/stat").read_text().splitlines():
        label, *fields = line.split()
        if label.startswith("cpu") and label[3:].isdigit() and int(label[3:]) in cpus:
            ticks = list(map(int, fields[:8]))
            total += sum(ticks)
            idle += sum(ticks[3:5])
    return total, idle


def run_stage(run_batch, engine, prompts, params, tag, mode, affinity):
    from benchmarks.ascend_w1_host import cpu_cgroups, cpu_stats
    from benchmarks.p109_publication import drain_audit, observe_publication
    from benchmarks.preemption import percentile

    if tag != "target":
        row = run_batch(engine, prompts, params, tag=tag)
        return row, dict(
            tokens=row["tokens"], hits=row["hits"], wall_s=row["wall_s"], issues=row["issues"]
        )
    levels = cpu_cgroups()
    before = cpu_stats(levels)
    cpus = set(affinity)
    total, idle = cpu_ticks(cpus)
    with observe_publication(engine.cache_manager, mode) as pub:
        row = run_batch(engine, prompts, params, tag=tag, timing_details=True)
    end_total, end_idle = cpu_ticks(cpus)
    after = cpu_stats(levels)
    wall, cpu = row["wall_s"], row["process_cpu_s"]
    spans = row["prefill_batches"]
    rows = sum(size for batch in spans for _, _, size in batch)
    logical = sum(map(len, prompts))
    n = len(prompts)
    perf = dict(
        wall_s=wall,
        request_s=n / wall,
        actual_prefill_tokens_s=rows / wall,
        logical_input_tokens_s=logical / wall,
        ttft_p50_ms=row["ttft_p50_ms"],
        ttft_p95_ms=percentile(row["ttft_ms"], 0.95),
        e2e_p50_ms=percentile(row["e2e_ms"], 0.5),
        e2e_p95_ms=percentile(row["e2e_ms"], 0.95),
        process_cpu_s=cpu,
        driver_thread_cpu_pct=100 * row["driver_thread_cpu_s"] / wall,
        process_cpu_pct_one_core=100 * cpu / wall,
        process_cpu_pct_affinity=100 * cpu / wall / len(cpus),
    )
    if mode == "time":
        pub_ms = pub["total_wall_ns"] / 1e6
        perf.update(
            publication_ms=pub_ms,
            publication_ms_per_request=pub_ms / n,
            publication_pct_of_wall=100 * pub_ms / (1000 * wall),
        )
    host = dict(
        affinity=sorted(os.sched_getaffinity(0)),
        levels=levels,
        affinity_busy_pct=(
            100 * (1 - (end_idle - idle) / (end_total - total)) if end_total > total else None
        ),
        cgroup_delta={
            p: {k: v - before[p][k] for k, v in stats.items() if k in before[p]}
            for p, stats in after.items()
            if p in before
        },
    )
    return row, dict(
        raw=row,
        logical_input_tokens=logical,
        actual_prefill_tokens=rows,
        request_chunks=sum(map(len, spans)),
        perf=perf,
        publication=pub,
        host=host,
        drain=drain_audit(engine.cache_manager),
    )


def worker(args):
    # Select the pinned runtime first, then load the common benchmark code.
    repo = Path.cwd().resolve()
    sys.path.insert(0, str(repo))
    import vllm_rlt

    if Path(vllm_rlt.__file__).resolve().parents[1] != repo:
        raise RuntimeError("runtime imported from wrong checkout")
    sys.path.insert(0, str(ROOT))
    import torch
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    from benchmarks import ascend_prefix_benefit as benefit
    from benchmarks.incremental_prefix_hash import SEED, git, save
    from vllm_rlt.device import resolve_device
    from vllm_rlt.models import OuroForCausalLM

    if Path(benefit.__file__).resolve().parents[1] != ROOT:
        raise RuntimeError("benchmark imported from wrong checkout")
    manifest = json.loads((args.out / "manifest.json").read_text())
    affinity = sorted(os.sched_getaffinity(0))
    sha = git(repo, "rev-parse", "HEAD")
    if sha != manifest["revisions"][args.arm] or affinity != manifest["affinity"]:
        raise RuntimeError("revision or inherited affinity mismatch")
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    if torch.npu.device_count() != 1:
        raise RuntimeError("expected one visible physical card")
    identity = dict(
        card=torch.npu.get_device_name(0),
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        dtype="bfloat16",
        hf32=bool(torch.npu.matmul.allow_hf32),
        affinity=affinity,
        omp=os.getenv("OMP_NUM_THREADS"),
        mkl=os.getenv("MKL_NUM_THREADS"),
        torch_threads=torch.get_num_threads(),
    )
    output = args.out / f"{args.label}-{args.arm}.json"
    result = dict(
        identity=identity, revision=sha, arm=args.arm, mode=args.mode, pid=os.getpid(), stages={}
    )
    original = benefit.batch_run

    def observe(engine, prompts, params, *, tag):
        row, result["stages"][tag] = run_stage(
            original, engine, prompts, params, tag, args.mode, affinity
        )
        save(output, result)
        return row

    with torch.inference_mode(), patch.object(benefit, "batch_run", observe):
        model = OuroForCausalLM.from_pretrained(
            args.checkpoint, device=device, dtype=torch.bfloat16
        ).eval()
        work = replace(benefit.WORKLOADS["W4"], outputs=4)
        result["cohort"] = benefit.measure_arm(
            model, work, SEED, 256, True, full_warmup=True, physical_blocks=5280
        )
    save(output, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["A", "B"], help=argparse.SUPPRESS)
    p.add_argument("--label", help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=["time", "counts"], help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.arm:
        worker(args)
        return
    from benchmarks.ascend_prefix_resident_capacity import fingerprint
    from benchmarks.incremental_prefix_hash import BASE, SEED, git, save
    from benchmarks.p109_hash_history import CANDIDATE
    from benchmarks.p109_prefill_report import summarize

    if not args.baseline or not args.candidate or not args.checkpoint.is_dir():
        p.error("supply both runtime checkouts and a local model")
    card = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not card.isdecimal():
        p.error("select one physical NPU in ASCEND_RT_VISIBLE_DEVICES")
    repos = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    rev = {a: git(path, "rev-parse", "HEAD") for a, path in repos.items()}
    if rev != {"A": BASE, "B": CANDIDATE}:
        p.error("expected A=0a5914f and B=7bf4733")
    for path in [*repos.values(), ROOT]:
        if git(
            path,
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "vllm_rlt",
            "benchmarks",
        ):
            p.error(f"dirty runtime or benchmarks: {path}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ckpt = args.checkpoint.resolve()
    save(
        out / "manifest.json",
        dict(
            revisions=rev,
            harness=git(ROOT, "rev-parse", "HEAD"),
            seed=SEED,
            model=str(ckpt),
            weights=fingerprint(ckpt),
            plan=PLAN,
            machine=platform.node(),
            physical_card=card,
            affinity=sorted(os.sched_getaffinity(0)),
            argv=sys.argv,
            input_length=4096,
            output_length=4,
            shared_prefix=3072,
            clients=32,
            residents=4,
            physical_blocks=5280,
            block=16,
            chunk=256,
            max_num_batched_tokens=1024,
            loops=4,
            dtype="bfloat16",
            cache=True,
            paged_fia=True,
        ),
    )
    for label, mode, order in PLAN:
        for arm in order:
            dest = out / f"{label}-{arm}.log"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--out",
                str(out),
                "--checkpoint",
                str(ckpt),
                "--arm",
                arm,
                "--mode",
                mode,
                "--label",
                label,
            ]
            with dest.open("w") as log:
                done = subprocess.run(
                    cmd,
                    cwd=repos[arm],
                    env=dict(os.environ, PYTHONPATH=str(repos[arm])),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if done.returncode:
                save(
                    out / "summary.json",
                    dict(
                        status="INCOMPLETE",
                        worker=dest.stem,
                        log=dest.name,
                        returncode=done.returncode,
                    ),
                )
                raise SystemExit(f"worker failed: {dest}")
    report = summarize(out)
    save(out / "summary.json", report)
    print(out / "summary.json", report["status"])
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
