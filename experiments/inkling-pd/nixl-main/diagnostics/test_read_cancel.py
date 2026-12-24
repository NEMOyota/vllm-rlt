"""CPU control plane with real UCX DRAM transfers. No GPU model steps.
Run via pytest from the PR checkout. Defaults to a local dram_peer.py.
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route
from vllm.entrypoints.serve.utils.api_utils import with_cancellation
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import RequestOutputCollector
from vllm.v1.request import RequestStatus

from poll_drivers import Receipts
from tests.plugin.conftest import scheduler_config_factory  # noqa: F401
from tests.plugin.test_pd_nixl import acknowledge, complete, config_for, request
from vllm_rlt.core.pd_nixl import InklingNixlScheduler


class Bridge:
    """Drive the pinned AsyncLLM stream and abort. Replace engine IPC at the scheduler edge."""

    log_requests = False
    abort = AsyncLLM.abort
    generate = AsyncLLM.generate

    def __init__(self, d, req, record):
        self.d, self.req, self.record = d, req, record
        self.output_processor = self.engine_core = self
        self.started, self.accepted = asyncio.Event(), asyncio.Event()

    async def add_request(self, request_id, prompt, *args, **kw):
        assert request_id == self.req.request_id and self.d.has_request(request_id)
        self.started.set()
        return RequestOutputCollector(RequestOutputKind.DELTA, request_id)

    def abort_requests(self, ids, internal):
        assert internal and list(ids) == [self.req.request_id]
        self.record("vllm.abort", ids=list(ids))
        return ids

    async def abort_requests_async(self, ids):
        ended = self.d.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
        assert ended == [self.req]
        self.record("accepted", rid=self.req.request_id)
        self.accepted.set()


async def disconnect(d, req, record):
    bridge = Bridge(d, req, record)

    @with_cancellation
    async def handle(raw_request):
        async def body():
            async for _ in bridge.generate(
                req.prompt_token_ids, req.sampling_params, req.request_id
            ):
                raise AssertionError("Decode ran while the read was pending")
                yield b""

        return StreamingResponse(body(), media_type="text/event-stream")

    async def http(r):
        await r.body()
        return await handle(raw_request=r)

    app = Starlette(routes=[Route("/v1/completions", http, methods=["POST"])])
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=3,
        )
    )
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
            await asyncio.sleep(0.005)
        url = (
            "http://127.0.0.1:%s/v1/completions"
            % server.servers[0].sockets[0].getsockname()[1]
        )
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            async with client.stream(
                "POST", url, json={"stream": True, "request_id": req.request_id}
            ) as resp:
                assert resp.status_code == 200
                await asyncio.wait_for(bridge.started.wait(), 3)
                record("client_closing_stream", rid=req.request_id)
            await asyncio.wait_for(bridge.accepted.wait(), 4)
    finally:
        server.should_exit = True
        await task


@contextmanager
def agent():
    machine = os.environ.get("PD261_READER")
    cmd = (
        [machine]
        if machine
        else [sys.executable, "-u", str(Path(__file__).with_name("dram_peer.py"))]
    )
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def command(op, **kw):
        if op != "ready":
            print(json.dumps(dict(op=op, **kw)), file=pr.stdin, flush=True)
        for line in pr.stdout:
            if line.startswith("PD261-REC "):
                result = json.loads(line.split(" ", 1)[1])
                assert result["op"] == op
                return result
        raise RuntimeError(f"transport helper exited during {op}: {pr.poll()}")

    try:
        yield command
        assert command("exit")["outstanding"] == 0
    finally:
        pr.stdin.close()
        pr.stdout.read()
        assert pr.wait(30) == 0


def mapping(meta):
    assert meta.awaiting_kvs
    result = []
    for local, remote in zip(meta.local_block_ids, meta.remote.block_ids, strict=True):
        assert 0 < len(local) <= len(remote)
        for src, dst in zip(remote[-len(local) :], local, strict=True):
            assert src > 0 and dst > 0
            result.append([src, dst])
    return result


def test_cancel_and_sibling(scheduler_config_factory, monkeypatch):  # noqa: F811
    events = []
    observed_dir = os.getenv("PD261_OBSERVER")
    cls = InklingNixlScheduler
    if observed_dir:
        from race_scheduler import RaceScheduler
        from hooks import ReadObserver, event as production_event
        from quality import save, lines, verify_case

        cls = RaceScheduler
        directory = Path(observed_dir)
        directory.mkdir(exist_ok=False)
        monkeypatch.setenv("PD261_OUT", str(directory))

    def record(name, **fields):
        if observed_dir and name == "client_closing_stream":
            production_event("client", "close", **fields)
        events.append(
            {"time_ns": time.monotonic_ns(), "case": label, "action": name, **fields}
        )

    def make(role):
        cfg, kv = config_for(scheduler_config_factory, role, tp=1, num_kv_blocks=36)
        return cls(cfg, kv, None, 4, 4)

    p, d = pair = (make("kv_producer"), make("kv_consumer"))
    label = "warm"

    def counters():
        return [s._kv_cache_manager.block_pool.get_num_free_blocks() for s in pair]

    free0 = counters()

    def held(s, rid):
        return sorted(
            b for group in s._kv_cache_manager.get_block_ids(rid) for b in group if b
        )

    calls = Counter()

    def observer(s, name):
        free = s._kv_cache_manager.free

        def check(req):
            rid = req.request_id
            assert rid not in s._receives and rid not in s._sending
            calls[rid] += 1
            record("free", role=name, rid=rid, pages=held(s, rid))
            return free(req)

        monkeypatch.setattr(s._kv_cache_manager, "free", check)

    observer(p, "P")
    observer(d, "D")

    def setup(rid, length=13):
        src = "p-" + rid
        reqp = request(src, prompt=list(range(1, length + 1)), max_tokens=1)
        reqp.kv_transfer_params = {"do_remote_decode": True}
        previous = set(p._sending)
        p.add_request(reqp)
        for _ in range(80):
            result = complete(p, p.schedule(), 42)
            if reqp.is_finished():
                break
            assert src not in p._sending and previous == p._sending
        assert reqp.is_finished() and p._sending == previous | {src}
        output = result[0].outputs[0]
        assert output.new_token_ids == [42]
        assert p.schedule().kv_connector_metadata.reqs_to_send
        params = json.loads(json.dumps(output.kv_transfer_params))
        prompt = [*reqp.prompt_token_ids, 42]
        req = request(rid, prompt=prompt, max_tokens=1)
        req.kv_transfer_params = params
        d.add_request(req)
        return req

    def forward(req):
        seen = []
        for _ in range(16):
            sched = d.schedule()
            for span in sched.spans:
                assert span.request_id == req.request_id
                seen.append(sched.op.value)
            complete(d, sched, 71)
            if req.is_finished():
                break
        assert len(seen) == 5 and req.output_token_ids[-1] == 71
        assert req.status != RequestStatus.FINISHED_ABORTED and not d.has_request(
            req.request_id
        )
        record(
            "sibling_or_successor_completed",
            rid=req.request_id,
            ops=seen,
            synthetic_token=71,
        )

    def deliver(dst, reply):
        received, sent = reply
        assert received == set(dst) and sent == {"p-" + x for x in dst}
        record("deliver_completion", dest=dst)
        acknowledge(d, finished_recving=received)
        acknowledge(p, finished_sending=sent)

    seen_cancel = set()
    recycled = set()
    try:
        with agent() as real:
            record("startup", **real("ready"))
            wire = Receipts(real, record)
            if observed_dir:
                wire.d.nixl_wrapper = ReadObserver(wire.d.nixl_wrapper, wire.d)

            def submit(group, gate):
                t0 = time.monotonic_ns()
                reply = wire.submit(
                    group, {k: mapping(v) for k, v in group.items()}, gate=gate
                )
                if observed_dir:
                    for key in group:
                        wire.d.nixl_wrapper.posted[key] = (t0, time.monotonic_ns())
                return reply

            for mode in ("scheduler", "http"):
                if observed_dir:
                    save(
                        directory / "targets.json",
                        {
                            "p-" + mode + "-target": mode,
                            "p-" + mode + "-sibling": "sibling",
                        },
                    )
                    t0 = time.monotonic_ns()
                label = mode
                x = setup(mode + "-target", 13)
                y = setup(mode + "-sibling", 15)
                target = x.request_id
                partner = y.request_id
                group = d.schedule().kv_connector_metadata.reqs_to_recv
                assert set(group) == {target, partner}
                dst = {k: held(d, k) for k in group}
                sources = {k: held(p, "p-" + k) for k in group}
                assert set(dst[target]).isdisjoint(dst[partner])
                recycled.update(seen_cancel.intersection(dst[partner] + dst[target]))
                observed = submit(group, True)
                record(
                    "submitted",
                    target=target,
                    sibling=partner,
                    pages=dst,
                    source=sources,
                    source_dest_pairs={k: mapping(v) for k, v in group.items()},
                    **observed,
                )

                def verify_inflight(action):
                    wire.check_pending()
                    poll = real("poll")
                    record(action, **poll)
                    assert (
                        poll["state"] == {target: "PROC", partner: "PROC"}
                        and poll["untouched"]
                    )
                    assert (
                        held(d, target) == dst[target]
                        and held(p, "p-" + target) == sources[target]
                    )
                    assert held(d, partner) == dst[partner] and not calls[target]
                    assert p._sending == {"p-" + partner, "p-" + target}
                    assert not d.schedule().spans

                verify_inflight("before_abort")
                if mode == "scheduler":
                    if observed_dir:
                        acknowledge(d)
                    else:
                        assert d.finish_requests(
                            [target], RequestStatus.FINISHED_ABORTED
                        ) == [x]
                    record("accepted", rid=target)
                else:
                    asyncio.run(asyncio.wait_for(disconnect(d, x, record), 12))
                assert x.status == RequestStatus.FINISHED_ABORTED
                assert not y.is_finished() and d.has_request(target)
                verify_inflight("after_abort")
                seen_cancel.update(dst[target])
                done = wire.drain()
                assert held(d, target) == dst[target] and calls[target] == 0
                deliver([target, partner], done)
                assert not d.has_request(target) and not held(d, target)
                assert calls[target] == 1 and not x.output_token_ids
                assert d.has_request(partner) and not y.is_finished()
                forward(y)
                assert counters() == free0
                z = setup(mode + "-successor", 23)
                dest = z.request_id
                step = d.schedule()
                meta = step.kv_connector_metadata.reqs_to_recv[dest]
                reused = sorted(
                    {b for _, b in mapping(group[target])}
                    & {b for _, b in mapping(meta)}
                )
                assert reused, (
                    "successor must exercise previously cancelled target page(s)"
                )
                recycled.update(reused)
                record(
                    "successor_post",
                    reused=reused,
                    source_dest_pairs=mapping(meta),
                    pages=held(d, dest),
                    **submit({dest: meta}, False),
                )
                deliver([dest], wire.drain())
                forward(z)
                assert all(
                    not s._request_states and not s._sending and not s._receives
                    for s in pair
                )
                assert counters() == free0
                record("closed", free=counters(), initial=free0, outstanding=0)
                if observed_dir:
                    related = sorted(
                        (
                            ev
                            for role in ("P", "D", "client", "worker")
                            for ev in lines(directory / (role + ".jsonl"))
                            if ev["t"] >= t0
                        ),
                        key=lambda x: x["t"],
                    )
                    case = dict(
                        events=related,
                        request={
                            what: dict(
                                source="p-" + req.request_id,
                                success=list(req.output_token_ids) == [71],
                            )
                            for what, req in zip(
                                ("target", "sibling", "successor"),
                                (x, y, z),
                                strict=True,
                            )
                        },
                        mode=mode,
                        outstanding=dict(
                            handles=len(wire.d.nixl_wrapper.posted),
                            recving=len(wire.d._recving_transfers),
                            metadata=len(wire.d._recving_metadata),
                            notifications=len(wire.d._pending_recv_notifs),
                        ),
                    )
                    save(directory / (mode + "-events.json"), case)
                    result = verify_case(**case)
                    assert result["status"] == "PASS"
                    save(directory / (mode + "-result.json"), result)
        assert recycled and len(calls) == 12 and set(calls.values()) == {1}
        record(
            "summary", freed_once=dict(calls), cancelled_pages_reused=sorted(recycled)
        )
    finally:
        monkeypatch.undo()
        for s in pair:
            s.shutdown()
        out = Path(os.environ.get("PD261_RECORD", "/tmp/pd261-read-cancel.json"))
        out.write_text(json.dumps(events, indent=2) + "\n")
