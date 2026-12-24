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
            timeout=540,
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
    # Use a common eight-token suffix. Long-prompt traces also exercise the 512 boundary.
    for key in ["match128", "match4096"]:
        for j in range(3):
            await r.window(key, "profile-warm", r.dual)
        for mode in ["ops", "full"]:
            await capture(r, key, mode)
