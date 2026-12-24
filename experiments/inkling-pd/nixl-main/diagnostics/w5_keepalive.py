"""Controlled loopback POST, no model. Cross only the HTTP keep-alive deadline.
The pause is between pool checkout and header send. No retries or mocked errors.
"""

import asyncio
import importlib.metadata as versions
import json
import time

import httpx
import uvicorn


async def main():
    application_calls = []

    async def p(scope, receive, send):
        assert scope["type"] == "http"
        data = bytearray()
        while True:
            x = await receive()
            if x["type"] == "http.disconnect":
                return
            data.extend(x.get("body", b""))
            if not x.get("more_body"):
                break
        assert len(json.loads(data)["prompt"]) == 1024
        application_calls.append(scope["path"])
        resp = b'{"choices":[{"token_ids":[42]}],"kv_transfer_params":{"do_remote_prefill":true,"remote_num_tokens":1024}}'
        await send(
            dict(
                type="http.response.start",
                status=200,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(resp)).encode()),
                ],
            )
        )
        await send(dict(type="http.response.body", body=resp))

    server = uvicorn.Server(
        uvicorn.Config(
            p,
            host="127.0.0.1",
            port=0,
            log_level="error",
            access_log=False,
            lifespan="off",
            timeout_keep_alive=5,
        )
    )
    job = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if job.done():
                await job
            await asyncio.sleep(0.01)
        url = "http://127.0.0.1:%d" % server.servers[0].sockets[0].getsockname()[1]

        async def probe(i, expiry, delay, wait):
            path = "/v1/completions/" + str(i)
            data = dict(
                model="inkling",
                prompt=list(range(1024)),
                temperature=0,
                max_tokens=1,
                ignore_eos=True,
                return_token_ids=True,
                kv_transfer_params={"do_remote_decode": True},
            )
            steps = []
            async with httpx.AsyncClient(
                timeout=240,
                trust_env=False,
                limits=httpx.Limits(
                    max_connections=80,
                    max_keepalive_connections=64,
                    keepalive_expiry=expiry,
                ),
            ) as client:
                r = await client.post(url + path, json=data)
                r.raise_for_status()
                t0 = time.perf_counter()

                async def trace(name, info):
                    steps.append([name, round(1000 * (time.perf_counter() - t0), 3)])
                    if name == "http11.send_request_headers.started" and delay:
                        await asyncio.sleep(delay)

                await asyncio.sleep(wait)
                t1 = time.perf_counter()
                try:
                    q = await client.post(
                        url + path, json=data, extensions={"trace": trace}
                    )
                    q.raise_for_status()
                    error = None
                except httpx.HTTPError as ex:
                    error = dict(
                        kind=type(ex).__name__, text=str(ex), cause=repr(ex.__cause__)
                    )
                return dict(
                    id=i,
                    expiry=expiry,
                    wait_ms=round((t1 - t0) * 1000, 3),
                    pause_after_checkout_ms=delay * 1000,
                    elapsed_ms=round((time.perf_counter() - t1) * 1000, 3),
                    error=error,
                    connect_new=any(
                        e[0] == "connection.connect_tcp.started" for e in steps
                    ),
                    steps=steps,
                    app_requests=application_calls.count(path),
                )

        cases = [
            (5.0, 0.0, 4.88),
            (5.0, 0.12, 4.94),
            (5.0, 0.12, 4.94),
            (5.0, 0.12, 4.94),
            (2.0, 0.12, 4.94),
            (2.0, 0.12, 4.94),
            (2.0, 0.12, 4.94),
            (5.0, 0.0, 5.12),
        ]
        results = await asyncio.gather(*(probe(i, *x) for i, x in enumerate(cases)))
        result = {
            "model": False,
            "server_keepalive_s": 5,
            "packages": {
                k: versions.version(k)
                for k in ("httpx", "httpcore", "uvicorn", "httptools")
            },
            "runs": results,
        }
        print(json.dumps(result, indent=2))
        for row in results:
            if row["id"] in (1, 2, 3):
                assert (
                    row["error"] and not row["connect_new"] and row["app_requests"] == 1
                )
            else:
                assert row["error"] is None and row["app_requests"] == 2
    finally:
        server.should_exit = True
        await job


if __name__ == "__main__":
    asyncio.run(main())
