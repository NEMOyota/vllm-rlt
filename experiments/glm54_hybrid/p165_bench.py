"""P16.5 two-host microbenchmarks. Timers never include correctness or CPU reporting."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

LOCAL = 8
WORLD = LOCAL * 2
HIDDEN = 6144  # GLM-5.4 activation width used for P14.
MIB = 1 << 20
P2P = ("forward", "reverse", "pingpong")


@dataclass(frozen=True)
class Point:
    scope: str
    op: str
    nbytes: int  # full collective tensor per rank, or bytes per P2P send
    pairs: int = 0
    repeats: int = 1
    trials: int = 101

    @property
    def width(self):
        return LOCAL if self.scope == "intra8" else WORLD

    @property
    def name(self):
        suffix = f"/{self.pairs}pairs" if self.pairs else ""
        return f"{self.scope}/{self.op}/{self.nbytes}{suffix}"

    @property
    def cross_bytes(self):
        # Logical bytes in ONE direction. AllToAll sends half its rows to the peer.
        if self.op in ("forward", "reverse"):
            return self.nbytes * self.pairs
        if self.op == "all_to_all" and self.width == WORLD:
            return self.nbytes * LOCAL // 2
        return None

    def members(self, node):
        if self.scope == "intra8":
            return list(range(node * LOCAL, (node + 1) * LOCAL))
        if self.pairs:
            # Only the initiators measure full round-trip latency.
            ends = 1 if self.op == "pingpong" else 2
            return [i * LOCAL + j for i in range(ends) for j in range(self.pairs)]
        return list(range(WORLD))


def plan():
    # Fixed requests across hosts. Keep one full world throughout the run.
    yield Point("world16", "all_reduce", 4 * 1024)
    yield Point("world16", "all_to_all", 64 * 1024 * WORLD)
    for scope in ("world16", "intra8"):
        for op in ("all_to_all", "all_reduce", "all_gather", "reduce_scatter"):
            rows = [16, 128, 512, 2048]
            if op == "all_reduce":
                rows.insert(0, 1)
            if op == "all_to_all":
                rows = [16, 32, 128, 512, 1024, 2048]
            for n in rows:
                yield Point(scope, op, n * HIDDEN * 2, trials=101 if n <= 128 else 21)
    # A sustained, balanced EP exchange, 4 MiB/destination per call.
    yield Point("world16", "all_to_all", 4 * MIB * WORLD, repeats=4, trials=11)
    for pairs in (1, LOCAL):
        yield Point("pair", "pingpong", 4096, pairs)
        for op in ("forward", "reverse"):
            yield Point("pair", op, 32 * MIB, pairs, repeats=4, trials=11)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def quantile(samples, q):
    return sorted(samples)[math.ceil(q * len(samples)) - 1]


def summarize(case, node, values, failed):
    """Take the slowest participating rank per sample before taking percentiles."""
    ids = case.members(node)
    if len(values) != WORLD or any(len(values[r]) != case.trials for r in ids):
        raise ValueError("incomplete rank timings")
    samples = [max(values[r][i] for r in ids) for i in range(case.trials)]
    if not all(math.isfinite(t) and t > 0 for t in samples):
        raise ValueError("invalid trial duration")
    p50 = quantile(samples, 0.50)
    row = dict(
        case=case.name,
        samples=case.trials,
        calls_per_sample=case.repeats,
        bad_ranks=failed,
        us_p50=round(p50, 2),
        us_p95=round(quantile(samples, 0.95), 2),
        us_p99=round(quantile(samples, 0.99), 2) if len(samples) >= 100 else None,
        us_max=round(max(samples), 2),
    )
    if case.op == "all_to_all":
        row["bytes_per_peer"] = case.nbytes // case.width
    if case.nbytes % (HIDDEN * 2) == 0:
        row["bf16_rows"] = case.nbytes // (HIDDEN * 2)
    if case.cross_bytes and not failed:
        # Durations are per call, not per burst. Decimal GB/s = bytes / (us * 1000).
        rate = case.cross_bytes / (p50 * 1000)
        row.update(
            direction={"forward": "0->1", "reverse": "1->0"}.get(case.op, "each_way"),
            bytes_per_direction=case.cross_bytes,
            GB_s=round(rate, 3),
            Gbit_s=round(rate * 8, 2),
        )
    return row


def collective(torch, dist, case, rank, group, device):
    """Preallocate tensors, including the full destination-dependent AllToAll pattern."""
    size = case.width
    op = case.op
    n = case.nbytes // 2
    lane = rank % size
    dtype = torch.bfloat16
    src = torch.empty(n // size if op == "all_gather" else n, device=device, dtype=dtype)
    dst = torch.empty(n // size if op == "reduce_scatter" else n, device=device, dtype=dtype)
    total = size * (size + 1) // 2
    if op == "all_to_all":
        # 0..255 are exactly representable by bf16. Use local group ranks for intra8.
        input_ids = torch.tensor([lane * size + i for i in range(size)], dtype=dtype, device=device)
        expected = [i * size + lane for i in range(size)]
    elif op == "all_gather":
        expected = list(range(1, size + 1))
    else:
        expected = [total]
    oracle = torch.tensor(expected, dtype=dtype, device=device).view(-1, 1)

    def prepare():
        if op == "all_to_all":
            src.view(size, -1).copy_(input_ids.view(-1, 1).expand(size, n // size))
        else:
            src.fill_(lane + 1)
        dst.fill_(-1)

    def run():
        if op == "all_reduce":
            dist.all_reduce(src, group=group)
        elif op == "all_gather":
            dist.all_gather_into_tensor(dst, src, group=group)
        elif op == "reduce_scatter":
            dist.reduce_scatter_tensor(dst, src, group=group)
        elif op == "all_to_all":
            dist.all_to_all_single(dst, src, group=group)
        else:
            raise ValueError(op)

    def check():
        output = src if op == "all_reduce" else dst
        return bool((output.view(len(expected), -1) == oracle).all().item())

    return prepare, run, check, src


def pair(torch, dist, case, rank, device):
    """One pair (0,8) or all eight disjoint pairs. Both endpoints participate."""
    peer = (rank + LOCAL) % WORLD
    source = rank // LOCAL == int(case.op == "reverse")
    rtt = case.op == "pingpong"
    tx = torch.full((case.nbytes // 2,), rank + 1, device=device, dtype=torch.bfloat16)
    rx = torch.empty_like(tx)

    def prepare():
        rx.fill_(-1)

    def run():
        if source:
            dist.send(tx, dst=peer)
            if rtt:
                dist.recv(rx, src=peer)
        else:
            dist.recv(rx, src=peer)
            if rtt:
                dist.send(tx, dst=peer)

    def check():
        return (source and not rtt) or bool((rx == peer + 1).all().item())

    return prepare, run, check, tx


def timed(torch, dist, case, rank, device, group, ctrl, sync):
    active = not case.pairs or rank % LOCAL < case.pairs
    if active:
        prepare, run, check, src = (
            pair(torch, dist, case, rank, device)
            if case.pairs
            else collective(torch, dist, case, rank, group, device)
        )
        prepare()
        run()
        sync()
        passed = check()
        if case.op == "all_reduce":
            src.zero_()  # in-place accumulation would otherwise overflow
        for _ in range(5):
            run()
        sync()
    else:
        passed = True
    dist.barrier(group=ctrl)
    samples = []
    for _ in range(case.trials):
        if case.repeats > 1:
            # Align independent pairs before each throughput burst, outside the timer.
            dist.barrier(group=ctrl)
        if active:
            start = time.perf_counter_ns()
            for _ in range(case.repeats):
                run()
            sync()
            samples.append((time.perf_counter_ns() - start) / (1000 * case.repeats))
        else:
            samples.append(0.0)
    if active:
        prepare()
        run()
        sync()
        passed = check() and passed
    msg = torch.tensor([int(passed), *samples], dtype=torch.float64, device="cpu")
    rows = [torch.empty_like(msg) for _ in range(WORLD)]
    dist.all_gather(rows, msg, group=ctrl)
    return [v[1:].tolist() for v in rows], [i for i, v in enumerate(rows) if not v[0].item()]


def worker(rank, *, cpu=False, cases=None):
    import torch
    import torch.distributed as dist

    lane = rank % LOCAL
    node = rank // LOCAL
    backend = "gloo" if cpu else "hccl"
    if cpu:
        device = torch.device("cpu")

        def sync():
            pass
    else:
        import torch_npu  # noqa: F401

        torch.npu.set_device(lane)
        device = torch.device("npu", lane)
        sync = torch.npu.synchronize
    marker = Path(f"rank-{rank}.json")
    progress = {"rank": rank, "points": 0, "complete": False}

    def note(phase):
        progress["phase"] = phase
        save(marker, progress)

    note("init")
    dist.init_process_group(backend, rank=rank, world_size=WORLD, timeout=timedelta(seconds=240))
    try:
        note("groups")
        ctrl = dist.new_group(backend="gloo", timeout=timedelta(seconds=240))
        local = None
        for base in (0, LOCAL):
            group = dist.new_group(list(range(base, base + LOCAL)), backend=backend)
            if base == node * LOCAL:
                local = group
        rows = []
        for case in cases if cases is not None else plan():
            progress["case"] = case.name
            note(case.name)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if lane == 0:
                print("BEGIN", stamp, case.name, flush=True)
            group = local if case.scope == "intra8" else dist.group.WORLD
            samples, errors = timed(torch, dist, case, rank, device, group, ctrl, sync)
            if lane == 0:
                row = summarize(case, node, samples, errors)
                row["utc"] = stamp
                row["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                rows.append(row)
                save(Path("results.json"), rows)
                with Path("samples.local.jsonl").open("a") as log:
                    log.write(json.dumps(dict(case=case.name, us=samples)) + "\n")
                print("POINT", case.name, row["us_p50"], row.get("GB_s"), errors, flush=True)
            progress["points"] += 1
        dist.barrier(group=ctrl)
        progress["complete"] = True
    finally:
        note("destroy")
        dist.destroy_process_group()
        note("destroyed")


if __name__ == "__main__":
    worker(int(os.environ["RANK"]))
