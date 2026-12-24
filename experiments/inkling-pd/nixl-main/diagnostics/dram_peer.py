"""Real NIXL READs in two private processes on an isolated UCX/TCP loopback.
Stall only the helper's own DRAM source process. Never delay or alter a poll result.
No model, CUDA, host registration of a GPU cache, or production code monkeypatching.
"""

import ctypes
import importlib.metadata as md
import json
import multiprocessing as mp
import os
import signal
import sys
import time

PAGE = 256 * 1024
NP = 96
SIZE = PAGE * NP
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    UCX_TLS="tcp,cuda_copy",
    UCX_NET_DEVICES="lo",
    UCX_LOG_LEVEL="warn",
    PYTHONUNBUFFERED="1",
)


def agent(name):
    from nixl._api import nixl_agent, nixl_agent_config

    return nixl_agent(
        name,
        nixl_agent_config(
            backends=["UCX"], capture_telemetry=True, enable_prog_thread=True
        ),
    )


def allocate(a, source):
    buf = ctypes.create_string_buffer(SIZE)
    addr = ctypes.addressof(buf)
    for i in range(NP):
        ctypes.memset(addr + i * PAGE, i + 1 if source else 0xDA, PAGE)
    reg = a.register_memory([(addr, SIZE, 0, "")], "DRAM")
    return buf, addr, reg


def source(pipe):
    a = agent("private_p")
    buf, addr, reg = allocate(a, True)
    pipe.send((a.get_agent_metadata(), addr))
    try:
        while pipe.poll(240):
            cmd = pipe.recv()
            if cmd == "end":
                break
            assert cmd == "notifs"
            pipe.send(
                [
                    x.decode()
                    for messages in a.get_new_notifs().values()
                    for x in messages
                ]
            )
    finally:
        a.deregister_memory(reg)
        a = None


def emit(**kw):
    print("PD261-REC " + json.dumps(kw, separators=(",", ":")), flush=True)


def run():
    pipe, child_end = mp.Pipe()
    src = mp.Process(target=source, args=(child_end,), daemon=True)
    src.start()
    child_end.close()
    held = False

    try:
        if not pipe.poll(40):
            raise TimeoutError("DRAM peer failed to initialize")
        mdsrc, srcptr = pipe.recv()
        a = agent("private_d")
        buf, ptr, reg = allocate(a, False)
        remote = a.add_remote_agent(mdsrc)
        observed = {}

        def start(pairs, notify=b""):
            assert pairs and all(0 <= i < NP and 0 <= j < NP for i, j in pairs)

            def desc(addr, which):
                return a.get_xfer_descs(
                    [(addr + x[which] * PAGE, PAGE, 0) for x in pairs], "DRAM"
                )

            h = a.initialize_xfer(
                "READ", desc(ptr, 1), desc(srcptr, 0), remote, notif_msg=notify
            )
            state = a.transfer(h)
            return h, state

        def complete(h):
            limit = time.monotonic() + 15
            while True:
                rc = a.check_xfer_state(h)
                if rc == "DONE":
                    break
                if rc != "PROC" or time.monotonic() > limit:
                    raise RuntimeError(str(rc))
                time.sleep(0.0003)
            a.release_xfer_handle(h)
            return rc

        warm, initial = start([(0, 0)])
        assert complete(warm) == "DONE" and buf.raw[:PAGE] == b"\1" * PAGE
        emit(
            op="ready",
            nixl=md.version("nixl"),
            memory="DRAM",
            transport="UCX/tcp/lo",
            warm=initial,
            processes=2,
        )
        for line in sys.stdin:
            cmd = json.loads(line)
            op = cmd["op"]
            if op == "exit":
                assert not observed and not held
                emit(op=op, outstanding=len(observed))
                break
            if op == "submit":
                assert not observed and not held
                pairs = cmd["jobs"]
                expected = {d: s for ps in pairs.values() for s, d in ps}
                assert len(expected) == sum(map(len, pairs.values()))
                ctypes.memset(ptr, 0xDA, SIZE)
                if cmd.get("gate", True):
                    os.kill(src.pid, signal.SIGSTOP)
                    held = True
                    pid, rc = os.waitpid(src.pid, os.WUNTRACED)
                    assert pid == src.pid and os.WIFSTOPPED(rc)
                posted = {}
                for key, ps in pairs.items():
                    handle, ret = start(ps, (cmd["sources"][key] + ":1").encode())
                    observed[key] = handle
                    posted[key] = ret
                emit(op=op, posted=posted, bytes=len(expected) * PAGE, gate=held)
            elif op == "poll":
                states = {k: a.check_xfer_state(h) for k, h in observed.items()}
                emit(
                    op=op,
                    state=states,
                    gate=held,
                    untouched=buf.raw == bytes([0xDA]) * SIZE,
                )

            elif op == "unblock":
                if held:
                    os.kill(src.pid, signal.SIGCONT)
                    held = False
                emit(op=op)
            elif op == "state":
                emit(op=op, state=a.check_xfer_state(observed[cmd["rid"]]))
            elif op == "stats":
                rec = a.get_xfer_telemetry(observed[cmd["rid"]])
                emit(
                    op=op,
                    stats={
                        k: getattr(rec, k)
                        for k in (
                            "totalBytes",
                            "descCount",
                            "postDuration",
                            "xferDuration",
                        )
                    },
                )
            elif op == "release":
                a.release_xfer_handle(observed.pop(cmd["rid"]))
                emit(op=op, outstanding=len(observed))
            elif op == "notify":
                assert not held
                pipe.send("notifs")
                if not pipe.poll(15):
                    raise TimeoutError("source did not report notifications")
                emit(op=op, notifications=pipe.recv())
            elif op == "verify":
                assert not held and not observed
                for i in range(NP):
                    val = expected[i] + 1 if i in expected else 0xDA
                    assert ctypes.string_at(ptr + PAGE * i, PAGE) == bytes([val]) * PAGE
                emit(
                    op=op,
                    verified=len(expected),
                    canary=NP - len(expected),
                    outstanding=len(observed),
                )
            else:
                raise ValueError(op)
        a.remove_remote_agent(remote)
        a.deregister_memory(reg)
        a = None
    finally:
        if held:
            os.kill(src.pid, signal.SIGCONT)
        if src.is_alive():
            try:
                pipe.send("end")
            except BrokenPipeError:
                pass
        src.join(timeout=12)
        if src.is_alive():
            src.terminate()
            src.join(2)
            raise RuntimeError("peer did not shut down gracefully")


if __name__ == "__main__":
    mp.set_start_method("fork")
    run()
