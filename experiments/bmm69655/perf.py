"""One backend per process and randomized case order; CUDA-event time per invocation."""

import json
import random
import statistics
import sys
import time

import torch
from replay import OUT, RAW, backend


def q95(v):
    return sorted(v)[int(0.95 * (len(v) - 1))]


name = sys.argv[1]
rnd = int(sys.argv[2])
op = backend(name)
data = torch.load(RAW / "small-s38-r0.pt", map_location="cpu", weights_only=True)
torch.manual_seed(257)
w = data["weights"]["down"][3:4].transpose(1, 2).cuda()
x = torch.randn(1, 128, 4608, dtype=torch.bfloat16, device="cuda")
widths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128]
random.Random(257 + rnd).shuffle(widths)
report = []
for m in widths:
    a = x[:, :m]
    t = time.monotonic()
    op(a, w)
    torch.cuda.synchronize()
    first = time.monotonic() - t
    t = time.monotonic()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = op(a, w)
    capture = time.monotonic() - t
    for mode in ("eager", "graph"):
        run = g.replay if mode == "graph" else lambda: op(a, w)
        for _ in range(30):
            run()
        torch.cuda.synchronize()
        # Pre-create event handles and enqueue ahead of the GPU. This avoids
        # timing Python dispatch on an empty GPU queue.
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(51)
        ]
        for start, end in events:
            start.record()
            end.record()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        torch.cuda._sleep(50_000_000)
        for start, end in events:
            start.record()
            run()
            end.record()
        torch.cuda.synchronize()
        samples = [start.elapsed_time(end) * 1000 for start, end in events]
        peak = torch.cuda.max_memory_allocated() - allocated
        report.append(
            dict(
                backend=name,
                round=rnd,
                m=m,
                mode=mode,
                p50_us=statistics.median(samples),
                p95_us=q95(samples),
                first_s=first,
                capture_s=capture,
                temp_plus_output_bytes=peak,
                samples_us=samples,
            )
        )
(OUT / f"queued-{rnd}-{name}.json").write_text(json.dumps(report))
