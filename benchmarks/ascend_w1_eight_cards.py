"""Launch one independent W1 process per card (0..7), then summarize this server."""

import argparse
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from threading import Event, Thread

from benchmarks.ascend_w1_eight_report import GROUPS, save, summarize
from benchmarks.ascend_w1_host import (
    card_assignments,
    cpu_cgroups,
    cpu_partitions,
    cpu_stats,
    monitor,
    smi,
)

ROOT = Path(__file__).resolve().parents[1]
MODULE = "benchmarks.ascend_w1_eight_cards"


def measured_stages(run_batch, phases, levels):
    def observe(engine, prompts, params, *, tag):
        before = cpu_stats(levels)
        started, cpu = time.time_ns(), time.process_time()
        row = run_batch(engine, prompts, params, tag=tag)
        ended, cpu_used = time.time_ns(), time.process_time() - cpu
        after = cpu_stats(levels)
        phases[tag] = dict(
            start_ns=started,
            end_ns=ended,
            process_cpu_s=cpu_used,
            cgroup_delta={
                path: {k: v - before[path][k] for k, v in stat.items() if k in before[path]}
                for path, stat in after.items()
                if path in before
            },
            **{
                k: row[k]
                for k in (
                    "wall_s",
                    "ttft_p50_ms",
                    "tpot_p50_ms",
                    "output_tok_s",
                    "hit_tokens",
                    "prefill_sdpa_calls",
                    "fia_calls",
                    "live_blocks_after",
                    "issues",
                )
            },
        )
        return row

    return observe


def worker(root, card):
    manifest = json.loads((root / "manifest.json").read_text())
    folder = root / f"card-{card}"
    pinned = manifest["cpu_sets"][card]
    pin_error = None
    try:
        os.sched_setaffinity(0, pinned)
    except OSError as exc:
        pin_error = str(exc)
    assignment = manifest["devices"][card]
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(assignment["runtime_id"]):
        raise ValueError("worker did not receive its single assigned device")
    # Runtime threads inherit affinity and visibility on creation.
    import torch
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    from benchmarks import ascend_single_fia_ab as ab
    from benchmarks.ascend_w1_ttft import SEED, W1

    device = ab.resolve_device("npu:0")
    torch.npu.set_device(device)
    if torch.npu.device_count() != 1:
        raise RuntimeError("worker must see exactly one NPU")
    torch.npu.matmul.allow_hf32 = False
    levels = cpu_cgroups()
    arm, state = GROUPS[card].split("_")
    identity = dict(
        run_id=manifest["run_id"],
        machine=manifest["machine"],
        host=socket.gethostname(),
        card=card,
        **assignment,
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        group=GROUPS[card],
        pid=os.getpid(),
        logical_device=torch.npu.current_device(),
        chip=torch.npu.get_device_name(0),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        hf32=bool(torch.npu.matmul.allow_hf32),
        cpu_sets_requested=pinned,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        pin_error=pin_error,
        cpu_cgroups=levels,
        task_queue=os.getenv("TASK_QUEUE_ENABLE"),
    )
    save(folder / "identity.json", identity)
    with torch.inference_mode():
        model = ab.OuroForCausalLM.from_pretrained(
            Path(manifest["checkpoint"]), device=device, dtype=torch.bfloat16
        ).eval()
        gc.collect()
        torch.npu.empty_cache()
        # Align the start of setup. Do not insert a wait between primer and target.
        (folder / "ready").touch()
        while not (root / "start").exists():
            if os.getppid() != manifest["launcher_pid"]:
                raise RuntimeError("launcher exited before start")
            time.sleep(0.1)
        phases = {}
        try:
            row = ab.run_arm(
                model, W1, SEED, arm, state, run_batch=measured_stages(ab.batch_run, phases, levels)
            )
        finally:
            save(folder / "stages.json", phases)
    save(folder / "result.json", dict(identity=identity, target=row))
    return int(bool(row["issues"]))


def launch(args):
    from benchmarks.ascend_prefix_resident_capacity import fingerprint
    from benchmarks.ascend_w1_ttft import SEED

    root = args.out.resolve()
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "config.json").is_file():
        raise ValueError(f"incomplete checkpoint: {checkpoint}")
    mode, sets = cpu_partitions(os.sched_getaffinity(0))
    mapping = smi("-m")
    devices = card_assignments(mapping)
    manifest = dict(
        devices=devices,
        npu_smi_mapping=mapping,
        run_id=uuid.uuid4().hex,
        machine=args.machine,
        host=socket.gethostname(),
        launcher_pid=os.getpid(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        checkpoint=str(checkpoint),
        files_sha256=fingerprint(checkpoint),
        seed=SEED,
        groups=GROUPS,
        affinity_mode=mode,
        cpu_sets=sets,
        argv=sys.orig_argv,
        omp_threads=1,
        mkl_threads=1,
        local_device=0,
    )
    root.mkdir(parents=True, exist_ok=False)
    save(root / "manifest.json", manifest)
    jobs = []
    stop = Event()
    sampler = Thread(
        target=monitor, args=(root / "npu-smi.jsonl", stop, mapping, devices), daemon=True
    )
    try:
        for card, group in enumerate(GROUPS):
            folder = root / f"card-{card}"
            folder.mkdir()
            env = dict(
                os.environ,
                ASCEND_RT_VISIBLE_DEVICES=str(devices[card]["runtime_id"]),
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
            )
            with (folder / "worker.log").open("w") as log:
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            MODULE,
                            "worker",
                            "--out",
                            str(root),
                            "--card",
                            str(card),
                        ],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            print(f"card {card}: {group}, PID {jobs[-1].pid}, CPUs {sets[card]}", flush=True)
        sampler.start()
        while any(
            p.poll() is None and not (root / f"card-{i}" / "ready").exists()
            for i, p in enumerate(jobs)
        ):
            time.sleep(0.2)
        (root / "start").touch()
        codes = [p.wait() for p in jobs]
        save(root / "exit_codes.json", codes)
    finally:
        stop.set()
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        for p in jobs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if sampler.is_alive():
            sampler.join()
    report = summarize(root)
    print(f"{report['status']}, {report['speed_screen']}. Results: {root}", flush=True)
    return int(report["status"] != "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("--machine", choices=("910B3", "910B4"), required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True, help="new directory on this server")
    sub = modes.add_parser("worker", help=argparse.SUPPRESS)
    sub.add_argument("--card", type=int, choices=range(8), required=True)
    sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "worker":
        return worker(args.out, args.card)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
