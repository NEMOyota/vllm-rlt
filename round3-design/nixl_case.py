"""Diagnostic single-READ A/B case, using the pinned candidate's wire.py helpers.

Run with both GPUs visible. For a native page map use the model worker; this
synthetic layout explicitly controls allocation, descriptor order and gaps.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch


def layout(size, count, regions, scattered, reverse):
    if not 1 <= regions <= count or size < count or size % count:
        raise ValueError("need equal integral descriptor lengths and nonempty regions")
    width = size // count
    pages = [(count - r + regions - 1) // regions for r in range(regions)]
    pitch = width * (2 if scattered else 1)
    slices = []
    for i in range(count):
        r = i % regions
        j = i // regions
        start = (pages[r] - 1 - j if reverse else j) * pitch
        slices.append((r, start, width))
    return [p*pitch for p in pages], slices


def recorded_layout(path, rank, size, count):
    data=json.loads(path.read_text())
    entries=data["source" if rank==0 else "destination"]
    if len(entries)!=count or sum(x["bytes"] for x in entries)!=size:
        raise ValueError("captured map has incorrect size")
    if len({x["region"] for x in entries})!=8 or len({x["group"] for x in entries})!=12:
        raise ValueError("expected 8 regions and 12 groups")
    # Preserve physical offsets/strides within each of eight independently registered regions.
    origins={r:min(x["offset"] for x in entries if x["region"]==r) for r in range(8)}
    slices=[(x["region"],x["offset"]-origins[x["region"]],x["bytes"]) for x in entries]
    lengths=[max(start+n for region,start,n in slices if region==r) for r in range(8)]
    for r in range(8):
        end=0
        for start,n in sorted((start,n) for region,start,n in slices if region==r):
            if start<end: raise ValueError("alias in captured payload")
            end=start+n
    return lengths,slices


def buffers(args, rank):
    lengths, slices = layout(args.kib*1024, args.count, args.regions, args.gaps,
                             rank == 1 and args.remap)
    if args.map:
        lengths, slices = recorded_layout(args.map,rank,args.kib*1024,args.count)
    device = f"cuda:{rank}"
    pool = [torch.full((n,), 255, dtype=torch.uint8, device=device) for n in lengths]
    views = [pool[r].narrow(0, start, n) for r,start,n in slices]
    gen = torch.Generator(device=device).manual_seed(701)
    expected = []
    for v in views:
        payload = torch.randint(0, 255, v.shape, device=device, dtype=v.dtype, generator=gen)
        if rank == 0:
            v.copy_(payload)
        else:
            expected.append(payload)
    torch.cuda.synchronize()
    return pool, views, expected


def timed(fn):
    start = time.monotonic_ns()
    value = fn()
    return value, time.monotonic_ns() - start


def producer(pipe, args):
    from wire import agent, gpu
    gpu(0)
    a = agent("round3-P")
    pool, views, _ = buffers(args, 0)
    reg, reg_ns = timed(lambda: a.register_memory(pool, backends=["UCX"]))
    desc, desc_ns = timed(lambda: a.get_xfer_descs(views))
    pipe.send((a.get_agent_metadata(), a.get_serialized_descs(desc), reg_ns, desc_ns))
    if pipe.recv() != "drained":
        raise RuntimeError("consumer did not drain")
    a.deregister_memory(reg)


def run(args):
    cold_start = time.monotonic_ns()
    sys.path.insert(0, str(args.harness.resolve(strict=True)))
    from wire import agent, gpu, recv
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    peer_proc = ctx.Process(target=producer, args=(child,args))
    peer_proc.start()
    child.close()
    try:
        gpu(1)
        a = agent("round3-D")
        pool, views, expected = buffers(args, 1)
        reg, reg_ns = timed(lambda: a.register_memory(pool, backends=["UCX"]))
        md, remote, p_reg, p_desc = recv(parent)
        peer, peer_ns = timed(lambda: a.add_remote_agent(md))
        remote_desc, remote_ns = timed(lambda: a.deserialize_descs(remote))
        local, local_ns = timed(lambda: a.get_xfer_descs(views))
        with args.out.open("x", encoding="utf8") as f:
            def record(**fields):
                print(json.dumps(fields), file=f, flush=True)
            record(kind="setup", kib=args.kib, requested_desc=args.count, regions=args.regions,
                   gaps=args.gaps, remap=args.remap, reuse=args.reuse, recorded_map=str(args.map or ""), gpu_source=0, gpu_destination=1,
                   ucx_tls=os.environ.get("UCX_TLS"), p_register_ns=p_reg, p_desc_ns=p_desc,
                   d_register_ns=reg_ns, add_remote_ns=peer_ns, deserialize_ns=remote_ns,
                   d_desc_ns=local_ns)
            handle=None
            for i in range(1 + args.warmup + args.reps):
                for buf in pool:
                    buf.fill_(255)
                torch.cuda.synchronize()
                init_ns=0
                if handle is None:
                    handle, init_ns = timed(lambda: a.initialize_xfer(
                        "READ",local,remote_desc,peer,backends=["UCX"]))
                begin = time.monotonic_ns()
                state = a.transfer(handle)
                posted = time.monotonic_ns()
                polls = 0
                while state != "DONE":
                    if state == "ERR" or time.monotonic_ns()-begin > 30_000_000_000:
                        raise RuntimeError(f"transfer failed or timed out: {state}")
                    state = a.check_xfer_state(handle)
                    polls += 1
                done = time.monotonic_ns()
                s = a.get_xfer_telemetry(handle)
                if s is None or s.totalBytes != args.kib*1024 or a.query_xfer_backend(handle) != "UCX":
                    raise RuntimeError("missing telemetry, wrong payload size or backend")
                if not all(torch.equal(v, e) for v,e in zip(views, expected, strict=True)):
                    raise RuntimeError("payload differs")
                if args.gaps:
                    width = args.kib*1024//args.count
                    if any((b.view(-1,2,width)[:,1,:] != 255).any().item() for b in pool):
                        raise RuntimeError("gap canary overwritten")
                phase = "first_after_metadata" if i == 0 else "warmup" if i <= args.warmup else "hot"
                record(kind="read", phase=phase, iteration=i, bytes=s.totalBytes, desc=s.descCount,
                       create_handle_ns=init_ns, submit_call_ns=posted-begin,
                       submit_to_observed_done_ns=done-begin, polls=polls,
                       cold_harness_to_done_ns=done-cold_start if i == 0 else None,
                       native_xfer_us=s.xferDuration, native_post_us=s.postDuration)
                if not args.reuse or i==args.warmup+args.reps:
                    a.release_xfer_handle(handle)
                    handle=None
        a.remove_remote_agent(peer)
        a.deregister_memory(reg)
        parent.send("drained")
        peer_proc.join(30)
        if peer_proc.exitcode != 0:
            raise RuntimeError("producer exit incomplete")
        with args.out.open("a", encoding="utf8") as f:
            print(json.dumps(dict(kind="end", expected_reads=1 + args.warmup + args.reps)), file=f)
    finally:
        if peer_proc.is_alive():
            peer_proc.terminate()
            peer_proc.join()
        parent.close()


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harness", type=Path, required=True, help="candidate examples/inkling_pd/h100")
    ap.add_argument("--out",type=Path,required=True)
    for k,v in (("kib",24576),("count",96),("regions",1),("reps",30),("warmup",5)):
        ap.add_argument("--"+k,type=int,default=v)
    ap.add_argument("--gaps",action="store_true")
    ap.add_argument("--remap",action="store_true")
    ap.add_argument("--reuse",action="store_true")
    ap.add_argument("--map",type=Path)
    args=ap.parse_args()
    if args.out.exists() or args.reps<1 or args.warmup<0:
        ap.error("provide a fresh output path and valid repetition counts")
    layout(args.kib*1024,args.count,args.regions,args.gaps,args.remap)
    run(args)
