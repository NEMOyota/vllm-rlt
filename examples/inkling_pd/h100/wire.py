"""Single-host NIXL device-memory READ. Only metadata crosses the control pipe."""

import json
import multiprocessing as mp
import statistics
import time
from pathlib import Path

import torch


def gpu(rank):
    torch.cuda.set_device(rank)
    name = torch.cuda.get_device_name(rank)
    if "H100" not in name or not torch.cuda.can_device_access_peer(rank, 1 - rank):
        raise RuntimeError(f"Phase A requires two peer-accessible H100s, got {name}")


def agent(name):
    from nixl import nixl_agent, nixl_agent_config

    return nixl_agent(name, nixl_agent_config(backends=["UCX"], capture_telemetry=True))


def recv(pipe):
    if not pipe.poll(60):
        raise TimeoutError("metadata peer timed out")
    return pipe.recv()


def pattern(n, iteration, device):
    return ((torch.arange(n, device=device, dtype=torch.int32) * 17 + iteration) % 251).to(
        torch.uint8
    )


def producer(pipe):
    gpu(0)
    a = agent("prefill")
    while (case := recv(pipe)) is not None:
        size, iteration = case
        src = pattern(size, iteration, "cuda:0")
        torch.cuda.synchronize()
        reg = a.register_memory(src, backends=["UCX"])
        if reg is None:
            raise RuntimeError("device registration failed")
        try:
            desc = a.get_serialized_descs(a.get_xfer_descs(src))
            pipe.send((a.get_agent_metadata(), desc))
            assert recv(pipe) == "complete"
        finally:
            a.deregister_memory(reg)


def main():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=producer, args=(child,))
    process.start()
    child.close()
    try:
        gpu(1)
        a = agent("decode")
        maps = Path("/proc/self/maps").read_text().splitlines()
        print(
            json.dumps(
                {
                    "loaded_transport_libraries": sorted(
                        {
                            row.split()[-1]
                            for row in maps
                            if any(x in row for x in ("libucp", "libuct", "libnixl"))
                        }
                    )
                }
            ),
            flush=True,
        )
        for size in [4096, 65536, 1048576, 8388608, 33554432]:
            times = []
            telemetry = []
            for i in range(12):
                parent.send((size, i))
                md, remote = recv(parent)
                peer = a.add_remote_agent(md)
                dst = torch.full((size,), 255, dtype=torch.uint8, device="cuda:1")
                torch.cuda.synchronize()
                reg = a.register_memory(dst, backends=["UCX"])
                if reg is None:
                    raise RuntimeError("destination registration failed")
                handle = a.initialize_xfer(
                    "READ",
                    a.get_xfer_descs(dst),
                    a.deserialize_descs(remote),
                    peer,
                    backends=["UCX"],
                )
                start = time.perf_counter()
                state = a.transfer(handle)
                while state != "DONE":
                    if state == "ERR" or time.perf_counter() - start > 15:
                        raise RuntimeError(f"NIXL read failed or timed out: {state}")
                    state = a.check_xfer_state(handle)
                elapsed = time.perf_counter() - start
                backend = a.query_xfer_backend(handle)
                if backend != "UCX" or not torch.equal(dst, pattern(size, i, "cuda:1")):
                    raise RuntimeError("backend or payload mismatch")
                sample = a.get_xfer_telemetry(handle)
                if sample.totalBytes != size:
                    raise RuntimeError("NIXL telemetry byte count mismatch")
                if i >= 2:
                    times.append(elapsed)
                    telemetry.append(
                        dict(
                            bytes=sample.totalBytes,
                            transfer_us=sample.xferDuration,
                            post_us=sample.postDuration,
                            descriptors=sample.descCount,
                        )
                    )
                a.release_xfer_handle(handle)
                a.remove_remote_agent(peer)
                a.deregister_memory(reg)
                parent.send("complete")
            median = statistics.median(times)
            print(
                json.dumps(
                    dict(
                        bytes=size,
                        backend=backend,
                        seconds=times,
                        telemetry=telemetry,
                        median_us=median * 1e6,
                        GB_per_s=size / median / 1e9,
                    )
                ),
                flush=True,
            )
        parent.send(None)
        process.join(20)
        if process.exitcode != 0:
            raise RuntimeError("producer did not exit cleanly")
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()


if __name__ == "__main__":
    main()
