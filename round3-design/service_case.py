"""Replay one Gate 4 wave or Gate 5 workload against already-running services."""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SHAPES = {"short": [(128, 128)], "prefill": [(4096, 128)], "decode": [(1024, 512)],
          "mixed": [(128, 128), (4096, 128), (1024, 512)],
          "boundary": [(511, 5), (512, 8), (513, 13), (32, 3)]}


ARM_ROUTES = {
    "A": ("single", "tmpfs"),
    "B": ("dual", "tmpfs"),
    "C": ("pd", "tmpfs"),
    "D": ("pd", "nixl"),
    "E": ("native_pd", "nixl"),
}


def make_plan(shape, count, rate, seed):
    rng = random.Random(seed)
    t = 0.0
    rows = []
    for i in range(count):
        if i and rate:
            t += rng.expovariate(rate)
        n, k = SHAPES[shape][i % len(SHAPES[shape])]
        rows.append(dict(index=i, input=n, output=k, arrival_s=t))
    return rows


def replay(plan, args, call, output):
    mode, backend = ARM_ROUTES[args.arm]
    prompts = [[(j * 17 + r["index"] * 113) % 10000 + 100 for j in range(r["input"])] for r in plan]
    def emit(obj):
        print(json.dumps(obj), file=output, flush=True)

    start = time.perf_counter()
    clock_ns=time.monotonic_ns()
    def send(row, submitted):
        launched = time.perf_counter() - start
        try:
            data = call(args.p, args.d, args.root, mode, prompts[row["index"]], row["output"],
                        row["index"], backend=backend, tp=1)
            result = dict(ok=True, **data)
        except Exception as exc:
            result = dict(ok=False, error_type=type(exc).__name__, error=str(exc)[:600])
        end = time.perf_counter() - start
        return dict(kind="request", **row, submitted_s=submitted, launch_s=launched,
                    complete_s=end, service_e2e_s=end-launched, client_queue_s=(launched-row["arrival_s"] if args.rate else launched-submitted), **result)

    emit(dict(kind="plan", start_monotonic_ns=clock_ns,arm=args.arm, mode="open" if args.rate else "closed",
              workers=args.workers, seed=args.seed, rate=args.rate, requests=plan))
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = []
        for row in plan:
            if args.rate:
                time.sleep(max(0, start + row["arrival_s"] - time.perf_counter()))
            jobs.append(pool.submit(send, row, time.perf_counter()-start))
        for job in as_completed(jobs):
            record = job.result()
            emit(record)
            failed += int(not record["ok"])
    emit(dict(kind="end", planned=len(plan), failed=failed,
              wall_s=time.perf_counter()-start))
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harness", type=Path, required=True, help="candidate examples/inkling_pd")
    for name in ("p", "d", "arm", "out", "root"):
        kwargs = {"type": Path} if name in ("out", "root") else {}
        if name == "arm":
            kwargs["choices"] = list(ARM_ROUTES)
        ap.add_argument("--"+name, required=True, **kwargs)
    ap.add_argument("--shape", choices=SHAPES, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--requests", type=int, required=True)
    ap.add_argument("--rate", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()
    if min(args.requests, args.workers) < 1 or args.rate < 0:
        ap.error("invalid request count, workers or arrival rate")
    sys.path.insert(0, str(args.harness.resolve(strict=True)))
    from bench import run_one

    plan = make_plan(args.shape, args.requests, args.rate, args.seed)
    with args.out.open("x", encoding="utf8") as output:
        failed = replay(plan, args, run_one, output)
    sys.exit(int(bool(failed)))
