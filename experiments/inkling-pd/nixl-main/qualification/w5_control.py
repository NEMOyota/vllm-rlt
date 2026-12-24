"""C8 CPU transport reproduction. Real sockets and proxy, synthetic service responses.

Shape the first wave of P replies with the eight archived P-return ages.
On request 8 only, inject a declared delay between pool checkout and send.
The free-running control is kept even if it hits an unforced disconnect.
"""

import asyncio
from collections import Counter
import json
import sys
import time
from pathlib import Path
import httpx
import uvicorn

from flows import Flow, current, exception_detail
from quality import read, save

HERE = Path(__file__).resolve().parent


async def run(src, ages, pool_age, checkout_pause):
    t = time.perf_counter
    requests = read(HERE / "w5-ids.json")
    received = {"P": [], "D": []}
    barrier = asyncio.Event()
    start = 0
    release = {}
    server_times = {}

    async def until(at):
        await asyncio.sleep(max(0, at - t()))

    def app(role):
        async def answer(scope, receive, send):
            nonlocal start
            row = int(dict(scope["headers"])[b"x-number"])
            body = bytearray()
            while True:
                x = await receive()
                if x["type"] == "http.disconnect":
                    return
                body.extend(x.get("body", b""))
                if not x.get("more_body", False):
                    break
            data = json.loads(body)
            assert data["prompt"][:1024] == requests[row]
            received[role].append(row)
            if role == "P":
                if row < 8:
                    if len(received["P"]) == 8:
                        start = t() + max(ages) + 0.02
                        barrier.set()
                    await asyncio.wait_for(barrier.wait(), 5)
                    await until(start - ages[row])
                assert data["max_tokens"] == 1
                reply = {
                    "choices": [{"token_ids": [71]}],
                    "kv_transfer_params": {
                        "remote_num_tokens": 1024,
                        "do_remote_prefill": True,
                    },
                }
                msg = json.dumps(reply).encode()
                typ = b"application/json"
                server_times[row] = t()
            else:
                assert data["max_tokens"] == 511
                if row < 8:
                    await until(start + (0 if row == 0 else 0.12 + row * 0.01))
                message = {
                    "choices": [{"token_ids": [72] * 511, "finish_reason": "length"}]
                }
                msg = b"data: " + json.dumps(message).encode() + b"\n\ndata: [DONE]\n\n"
                typ = b"text/event-stream"
            await send(
                dict(
                    type="http.response.start",
                    status=200,
                    headers=[
                        (b"content-type", typ),
                        (b"content-length", str(len(msg)).encode()),
                    ],
                )
            )
            await send(dict(type="http.response.body", body=msg))

        return answer

    servers = {
        k: uvicorn.Server(
            uvicorn.Config(
                app(k),
                host="127.0.0.1",
                port=0,
                log_level="error",
                access_log=False,
                timeout_keep_alive=5,
                lifespan="off",
            )
        )
        for k in received
    }
    jobs = [asyncio.create_task(server.serve()) for server in servers.values()]

    class Deadline(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, req):
            note = current.get()
            j = note["id"]
            role = "P" if not note["ops"] else "D"
            req.headers["x-number"] = str(j)

            async def trace(name, info):
                note["ops"].append((role, name, t()))
                if (
                    j == 8
                    and role == "P"
                    and name == "http11.send_request_headers.started"
                ):
                    note["ages_at_checkout_ms"] = {
                        i: (t() - s) * 1000 for i, s in release.items() if i < 8
                    }
                    if checkout_pause:
                        await asyncio.sleep(checkout_pause)

            req.extensions["trace"] = trace
            return await super().handle_async_request(req)

    try:
        async with asyncio.timeout(14):
            while not all(s.started for s in servers.values()):
                await asyncio.sleep(0.01)
            urls = {
                role: "http://127.0.0.1:%d" % s.servers[0].sockets[0].getsockname()[1]
                for role, s in servers.items()
            }
            transport = Deadline(
                limits=httpx.Limits(
                    max_connections=80,
                    max_keepalive_connections=64,
                    keepalive_expiry=pool_age,
                ),
                retries=0,
                trust_env=False,
            )
            async with httpx.AsyncClient(
                timeout=240, transport=transport, trust_env=False
            ) as client:
                flow = Flow(client, urls, HERE, src)
                sem = asyncio.Semaphore(8)

                async def one(j, prompt):
                    async with sem:
                        note = {"id": j, "ops": [], "ids": 0}
                        ctx = current.set(note)
                        try:
                            async for ids in flow.proxy.generate(
                                client, urls["P"], urls["D"], prompt, 512
                            ):
                                if not note["ids"]:
                                    release[j] = t()
                                note["ids"] += len(ids)
                        except Exception as e:
                            note.update(error=str(e), exceptions=exception_detail(e))
                        finally:
                            current.reset(ctx)
                        return note

                observations = await asyncio.gather(
                    *(one(i, p) for i, p in enumerate(requests))
                )
                failures = [q for q in observations if q["ids"] != 512]
                return dict(
                    expiry_s=pool_age,
                    injected_post_checkout_pause_ms=1000 * checkout_pause,
                    observed_offers=64,
                    completed=64 - len(failures),
                    failed_cases=failures,
                    server_received={role: len(v) for role, v in received.items()},
                    missing_from_application={
                        role: sorted(set(range(64)) - set(v))
                        for role, v in received.items()
                    },
                    calls_by_role={
                        role: dict(Counter(v)) for role, v in received.items()
                    },
                    target=observations[8],
                )
    finally:
        for server in servers.values():
            server.should_exit = True
        await asyncio.gather(*jobs)


async def suite(src, path, record):
    meta = read(record)
    ages = [e["age_ms"] / 1000 for e in meta["prior_returns"]]
    assert [e["idx"] for e in meta["prior_returns"]] == list(range(8))
    out = {
        "model": False,
        "transport": "real HTTP/1.1 loopback, synthetic P/D responses",
        "conditions": "Only wave-one P spacing and nominal D0 finish follow archive timing. D replies are synthetic. No transfer.",
        "archive": meta["source_archive_sha256"],
        "cases": [],
    }
    for expiry, delay in [(5.0, 0.0), (5.0, 0.012), (2.0, 0.012)]:
        result = await run(src, ages, expiry, delay)
        out["cases"].append(result)
        save(path, out)
        print(
            "C8",
            expiry,
            delay,
            result["completed"],
            result["missing_from_application"],
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(suite(*(Path(a) for a in sys.argv[1:])))
