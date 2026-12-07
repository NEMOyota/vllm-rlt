"""Replay identical seeded request arrivals across all hardware allocations."""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import numpy as np
from bench import run_one


def replay(p, d, root, arm, tp, out, *, smoke=False):
    shapes = [(128, 128), (4096, 128), (1024, 512)]
    cases = (
        [("burst", [(128, 5)], 8, 0), ("staggered", [(513, 8), (32, 4), (256, 13)], 8, 4.0)]
        if smoke
        else [
            (name, choices, c, rate)
            for name, choices in zip(
                ["short", "prefill", "decode", "mixed"],
                [[shapes[0]], [shapes[1]], [shapes[2]], shapes],
                strict=True,
            )
            for c, rate in [(1, 0), (4, 1.0), (8, 4.0), (8, 0)]
        ]
    )
    mode = {"tp4": "single", "single": "single", "dual": "dual", "nixl": "pd", "tmpfs": "pd"}[arm]
    backend = "nixl" if arm == "nixl" else "tmpfs"
    run_one(p, d, root, mode, [123, 234, 345], 3, 0, backend=backend, tp=tp)
    logs = [p for p in (out.parent / "decode.log", out.parent / "prefill.log") if p.is_file()]
    for name, choices, c, rate in cases:
        for rep in range(1 if smoke else 3):
            cursors = {log: log.stat().st_size for log in logs}
            rng = random.Random(1729 + rep)
            total = 8 if smoke else max(8, 2 * c)
            start_unix_s = time.time()
            t0 = time.monotonic()

            def request(index, shape, arrival):
                length, n = shape
                ids = [(i * 17 + index * 113) % 10000 + 100 for i in range(length)]
                launched = time.monotonic() - t0
                row = run_one(p, d, root, mode, ids, n, index, backend=backend, tp=tp)
                row.update(
                    index=index,
                    input=length,
                    output=n,
                    arrival_s=arrival,
                    client_queue_s=launched - arrival,
                    launch_s=launched,
                )
                return row

            with ThreadPoolExecutor(c) as pool:
                jobs = []
                arrival = 0.0
                for i in range(total):
                    if i and rate:
                        arrival += rng.expovariate(rate)
                    time.sleep(max(0, t0 + arrival - time.monotonic()))
                    jobs.append(pool.submit(request, i, choices[i % len(choices)], arrival))
                rows = [j.result() for j in jobs]
            wall = time.monotonic() - t0
            timing = {
                "ttft": [r["ttft"] for r in rows],
                "tpot": [r["tpot"] for r in rows],
                "itl": [v for r in rows for v in r["itl"]],
            }
            result = dict(
                arm=arm,
                case=name,
                rate=rate,
                concurrency=c,
                rep=rep,
                wall_s=wall,
                start_unix_s=start_unix_s,
                output_tok_s=sum(r["output"] for r in rows) / wall,
                latency_s={k: [median(v), float(np.quantile(v, 0.95))] for k, v in timing.items()},
                requests=rows,
            )
            stats = []
            for log, pos in cursors.items():
                with log.open("rb") as file:
                    file.seek(pos)
                    for line in file:
                        if b"Inkling NIXL transfer stats " in line:
                            stats.append(
                                json.loads(line.split(b"Inkling NIXL transfer stats ", 1)[1])
                            )
            result["native_telemetry"] = stats
            if arm == "nixl":
                measured = [
                    (b, t)
                    for log in stats
                    for b, t in zip(log["bytes_transferred"], log["transfer_duration"], strict=True)
                ]
            elif arm == "tmpfs":
                measured = [
                    (record["bytes"], record["seconds"])
                    for row in rows
                    for key, record in row["transfers"].items()
                    if key.startswith("import.")
                ]
            else:
                measured = []
            if measured:
                result["transfer_samples"] = len(measured)
                result["payload_bytes_summed"] = sum(b for b, _ in measured)
                result["transfer_latency_s_p50_p95"] = np.quantile(
                    [t for _, t in measured], [0.5, 0.95]
                ).tolist()
                result["effective_GBps_p50_p95"] = np.quantile(
                    [b / t / 1e9 for b, t in measured if t > 0], [0.5, 0.95]
                ).tolist()
            with out.open("a") as f:
                print(json.dumps(result), file=f)
