"""Run the real example main() against private, synthetic ASGI endpoints.

Use the example's native limits. The only timing injection is a declared
stall after the second colocated request checks out a connection.
"""

import argparse
import asyncio
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import httpx
import uvicorn


async def exercise(src, delay):
    sys.path.insert(0, str(src / "examples/inkling_pd"))
    bench = importlib.import_module("bench")
    event = []
    wave = []
    p_return = 0

    def app(role):
        async def asgi(scope, receive, send):
            nonlocal p_return
            raw = bytearray()
            while True:
                x = await receive()
                if x["type"] == "http.disconnect":
                    return
                raw.extend(x.get("body", b""))
                if not x.get("more_body", False):
                    break
            data = json.loads(raw)
            request_type = "stream" if data.get("stream") else "generate"
            wave.append((role, request_type))
            if request_type == "generate":
                assert role == "P" and len(data["prompt"]) == 1024
                p_return = time.perf_counter()
                body = json.dumps(
                    dict(
                        choices=[dict(token_ids=[71])],
                        kv_transfer_params=dict(
                            do_remote_prefill=True, remote_num_tokens=1024
                        ),
                    )
                ).encode()
                mime = b"application/json"
            else:
                if role == "D":
                    await asyncio.sleep(max(0, p_return + 4.935 - time.perf_counter()))
                payload = {"choices": [{"token_ids": [71] * data["max_tokens"]}]}
                body = (
                    b"data: " + json.dumps(payload).encode() + b"\n\ndata: [DONE]\n\n"
                )
                mime = b"text/event-stream"
            await send(
                dict(
                    type="http.response.start",
                    status=200,
                    headers=[
                        (b"content-type", mime),
                        (b"content-length", str(len(body)).encode()),
                    ],
                )
            )
            await send(dict(type="http.response.body", body=body))

        return asgi

    servers = {
        k: uvicorn.Server(
            uvicorn.Config(
                app(k),
                host="127.0.0.1",
                port=0,
                log_level="error",
                access_log=False,
                lifespan="off",
                timeout_keep_alive=5,
            )
        )
        for k in ("P", "D")
    }
    futures = [asyncio.create_task(x.serve()) for x in servers.values()]
    try:
        while not all(v.started for v in servers.values()):
            await asyncio.sleep(0.01)
        urls = {
            role: "http://127.0.0.1:%d" % s.servers[0].sockets[0].getsockname()[1]
            for role, s in servers.items()
        }
        original = httpx.AsyncHTTPTransport.handle_async_request
        i = 0

        async def observe(client, req):
            nonlocal i
            i += 1
            if i == 4:

                async def tap(name, details):
                    event.append(
                        [name, round(1000 * (time.perf_counter() - p_return), 2)]
                    )
                    if name == "http11.send_request_headers.started" and delay:
                        await asyncio.sleep(delay)

                req.extensions["trace"] = tap
            return await original(client, req)

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            argv = [
                "bench.py",
                "--prefill",
                urls["P"],
                "--decode",
                urls["D"],
                "--output",
                str(output),
                "--cases",
                "1024/512",
                "1024/512",
                "--concurrency",
                "1",
            ]
            err = None
            with (
                patch.object(httpx.AsyncHTTPTransport, "handle_async_request", observe),
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    await bench.main()
                except httpx.HTTPError as exc:
                    err = {
                        "type": type(exc).__name__,
                        "text": str(exc),
                        "cause": repr(exc.__cause__),
                    }
            return dict(
                model=False,
                workload="two consecutive 1024/512 cases at C1",
                server_keepalive_s=5,
                checkout_pause_ms=delay * 1000,
                error=err,
                calls=i,
                reached=wave,
                rows=len(output.read_text().splitlines()),
                fourth_http_call=event,
            )
    finally:
        for s in servers.values():
            s.should_exit = True
        await asyncio.gather(*futures)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkout", type=Path)
    p.add_argument("--stall", type=float, default=0.12)
    a = p.parse_args()
    print(json.dumps(asyncio.run(exercise(a.checkout.resolve(), a.stall)), indent=2))
