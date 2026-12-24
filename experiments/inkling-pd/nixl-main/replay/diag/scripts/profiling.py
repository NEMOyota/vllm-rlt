"""Out-of-band paired torch traces. Profiler is absent from all official service arguments."""

import asyncio
import time

from measure import save


def options(mode, tag):
    assert mode in ("ops", "full")
    return dict(
        profile_prefix=tag,
        profiler_kwargs=dict(
            record_shapes=mode == "full",
            profile_memory=mode == "full",
            with_stack=mode == "full",
            with_flops=False,
        ),
    )


async def capture(r, key, mode):
    tag = key + "-" + mode
    folder = r.work / "profiles" / tag
    folder.mkdir(parents=True)
    roles = ["P"] if r.dual else ["P", "D"]
    before = {s: set((r.work / s / "trace").rglob("*.pt.trace.json.gz")) for s in roles}
    request = options(mode, tag)
    save(folder / "options.json", request)
    calls = []
    armed = []

    async def send(s, command):
        started = time.time_ns()
        response = await r.client.post(
            r.urls[s] + "/" + command,
            timeout=720,
            **(dict(json=request) if command == "start_profile" else {}),
        )
        calls.append(
            dict(
                role=s,
                action=command,
                start=started,
                end=time.time_ns(),
                status=response.status_code,
            )
        )
        response.raise_for_status()
        if command == "start_profile":
            armed.append(s)

    reports = {}
    for s in roles:
        await r.rpc(s, "pd_observe", True, False, False)
    print("PROFILE", r.arm, tag, flush=True)
    try:
        await asyncio.gather(*(send(s, "start_profile") for s in roles))
        start = time.time_ns()
        req = await r.window(key, "profile", r.dual)
        stop = time.time_ns()
        save(folder / "request.json", dict(start_ns=start, end_ns=stop, rows=req))
    finally:
        result = await asyncio.gather(
            *(send(s, "stop_profile") for s in armed), return_exceptions=True
        )
        for s in roles:
            reports[s] = (await r.rpc(s, "pd_observe", False))[0]
        save(folder / "timing.json", dict(calls=calls, routes=reports))
        for val in result:
            if isinstance(val, Exception):
                raise val
    files = {}
    for s in roles:
        written = set((r.work / s / "trace").rglob("*.pt.trace.json.gz")) - before[s]
        assert len(written) == 1, (s, tag, written)
        path = written.pop()
        assert path.stat().st_size > 4096
        dest = folder / (s + ".pt.trace.json.gz")
        path.rename(dest)
        files[s] = dest.stat().st_size
    print("PROFILE SAVED", tag, files, flush=True)
    save(folder / "files.json", files)


async def exercise(r):
    if r.arm == "auditG":
        await reproduce_unicode(r)
    # Add the first exact request in the W1 and W3 plans, with original output lengths.
    # Match the full speed-test suffix and keep the short diagnostic requests.
    save(r.work / "precision-before.json", {s: (await r.rpc(s, "pd_precision"))[0] for s in r.urls})
    for key in ["match128", "match4096"]:
        for j in range(3):
            await r.window(key, "profile-warm", r.dual)
        for mode in ["ops", "full"]:
            await capture(r, key, mode)

    for key, plan in [("W1", "W1-c1-n8-0"), ("W3", "W3-c1-n8-0")]:
        row = r.plans[plan]["requests"][0]
        assert row["count"] == 128 and row["index"] == 0 and not row["allow_eos"]
        r.plans[key] = dict(concurrency=1, rate=0, requests=[row])
        for _ in range(8):
            await r.window(key, "profile-warm", r.dual)
        for mode in ("ops", "full"):
            await capture(r, key, mode)
    save(r.work / "precision-after.json", {s: (await r.rpc(s, "pd_precision"))[0] for s in r.urls})


async def reproduce_unicode(r):
    """Dedicated G on the same SSD. Preserve only the implicated JSON event in escaped form."""
    import json
    import re

    import httpx
    from proxy import generate

    class RawWire:
        def __init__(self):
            self.chunks = []

        def stream(self, method, url, **kw):
            base = r.client.stream(method, url, **kw)
            captured = self.chunks

            class Tee:
                async def __aenter__(self):
                    self.response = await base.__aenter__()
                    return self

                def raise_for_status(self):
                    return self.response.raise_for_status()

                async def aiter_bytes(self):
                    async for chunk in self.response.aiter_bytes():
                        captured.append(chunk)
                        yield chunk

                async def __aexit__(self, *exc):
                    return await base.__aexit__(*exc)

            return Tee()

        def post(self, *args, **kwargs):
            return r.client.post(*args, **kwargs)

    verdicts = []
    for index in (26, 35):
        source = r.plans["W3-c1-n64-0"]["requests"][index]
        case = RawWire()
        tokens = []
        async for ids in generate(
            case, r.urls["P"], r.urls["D"], source["prompt"], source["count"]
        ):
            tokens.extend(ids)
        wire = b"".join(case.chunks)
        (r.work / f"wire-{index}.sse").write_bytes(wire)
        bad = None
        # Feed the same recorded bytes into the former HTTPX client.
        async for line in httpx.Response(200, content=wire).aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                try:
                    json.loads(line[6:])
                except json.JSONDecodeError as e:
                    bad = str(e)
                    break
        verdicts.append(
            dict(
                index=index,
                total=len(tokens),
                first=tokens[:2],
                old_error=bad,
                format_chars=[
                    f"U+{ord(m):04X}"
                    for m in re.findall("[\u0085\u2028\u2029]", wire.decode("utf-8"))
                ],
                chunks=[len(x) for x in case.chunks],
            )
        )
    save(r.work / "unicode-verification.json", verdicts)
