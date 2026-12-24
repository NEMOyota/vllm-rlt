"""Untimed H100 checks. Timestamps use the host's shared monotonic clock."""

import asyncio
import contextvars
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import httpx

from hooks import event, marker
from quality import check_transfer, lines, one, read, save, verify_case

HERE = Path(__file__).resolve().parent
current = contextvars.ContextVar("current", default=None)


def exception_detail(error):
    seen = set()
    chain = []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(
            {
                "type": f"{type(error).__module__}.{type(error).__name__}",
                "repr": repr(error)[:450],
                "args": repr(error.args)[:450],
            }
        )
        error = error.__cause__ or error.__context__
    return chain


class TracedPool(httpx.AsyncHTTPTransport):
    """Capture pool failures without replaying a POST or changing the timeout."""

    async def handle_async_request(self, req):
        audit = current.get()
        if audit is None:
            return await super().handle_async_request(req)
        role = "P" if not audit["calls"] else "D"
        label = f"{audit['id']}-{role}"
        req.headers["x-diagnostic-id"] = label
        entry = dict(id=label, role=role, t=time.monotonic_ns(), operations=[])
        audit["calls"].append(entry)

        async def trace(name, info):
            entry["operations"].append([name, time.monotonic_ns()])

        req.extensions["trace"] = trace
        response = await super().handle_async_request(req)
        entry.update(status=response.status_code, headers_ns=time.monotonic_ns())
        stream = response.extensions.get("network_stream")
        if stream:
            addr = stream.get_extra_info("client_addr")
            if addr:
                entry["port"] = addr[1]
        return response


class Flow:
    def __init__(self, client, urls, work, src):
        self.client, self.urls, self.work = client, urls, work
        os.environ["PD261_OUT"] = str(work)
        spec = importlib.util.spec_from_file_location(
            "example_proxy", src / "examples/inkling_pd/proxy.py"
        )
        self.proxy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.proxy)

    async def rpc(self, role, method, *args):
        response = await self.client.post(
            self.urls[role] + "/collective_rpc",
            json={"method": method, "args": list(args)},
            timeout=120,
        )
        response.raise_for_status()
        return one(response.json()["results"], method)

    async def generate(self, client, prompt, count, split):
        return [
            i
            async for seq in self.proxy.generate(
                client, self.urls["P"], self.urls["D"] if split else None, prompt, count
            )
            for i in seq
        ]

    async def divergence(self, arm, sample):
        key = sample["key"]
        history = sample["history"]
        prompt = sample["prompt"]
        if not history:
            raise ValueError("this replay controls at least T0")
        for leg in ("local", "split"):
            dest = self.work / key / leg
            dest.mkdir(parents=True, exist_ok=False)
            local = leg == "local"
            armed = []
            roles = {}
            ids = []
            try:
                for role in ("P",) if local else ("P", "D"):
                    await self.rpc(
                        role,
                        "observe_case",
                        True,
                        key,
                        history,
                        len(prompt),
                        arm in ("A", "S"),
                        local,
                    )
                    armed.append(role)
                ids = await self.generate(
                    self.client, prompt, len(history) + 1, not local
                )
                if len(ids) != len(history) + 1 or ids[:-1] != history:
                    raise ValueError("forced-prefix token check failed")
            finally:
                for role in armed:
                    roles[role] = await self.rpc(role, "observe_case", False)
                    save(dest / (role + ".json"), roles[role])
            outcome = {"ids": ids, "roles": roles}
            if not local and arm in ("F", "G"):
                outcome["transfer"] = check_transfer(roles["P"], roles["D"])
            save(dest / "results.json", outcome)

    async def w5(self):
        ids = read(HERE / "w5-ids.json")
        report = []
        for expiry in (5.0, 2.0):
            group = f"pool-{int(expiry)}"
            pool = TracedPool(
                limits=httpx.Limits(
                    max_connections=80,
                    max_keepalive_connections=64,
                    keepalive_expiry=expiry,
                ),
                trust_env=False,
                retries=0,
            )
            sem = asyncio.Semaphore(8)
            async with httpx.AsyncClient(
                transport=pool, trust_env=False, timeout=240
            ) as client:

                async def one_req(j, prompt, kind):
                    request = dict(
                        id=f"{group}-{kind}-{j}", calls=[], queued=time.monotonic_ns()
                    )
                    async with sem:
                        ctx = current.set(request)
                        request["start"] = time.monotonic_ns()
                        try:
                            got = await self.generate(client, prompt, 512, True)
                            request.update(
                                success=len(got) == 512,
                                received=len(got),
                                sha256=hashlib.sha256(
                                    json.dumps(got).encode()
                                ).hexdigest(),
                            )
                        except Exception as exc:
                            request.update(
                                success=False, exception=exception_detail(exc)
                            )
                        finally:
                            request["end"] = time.monotonic_ns()
                            current.reset(ctx)
                            with (self.work / (group + ".jsonl")).open("a") as f:
                                f.write(json.dumps(request) + "\n")
                        return request

                for kind, plans in (("warm", [ids[0]] * 8), ("diagnostic", ids)):
                    outcomes = await asyncio.gather(
                        *(one_req(i, p, kind) for i, p in enumerate(plans))
                    )
                    report.append(
                        dict(
                            group=group,
                            kind=kind,
                            attempts=len(outcomes),
                            failed=[x["id"] for x in outcomes if not x["success"]],
                        )
                    )
        logs = lines(self.work / "api-P.jsonl") + lines(self.work / "api-D.jsonl")
        for group in report:
            prefix = group["group"] + "-" + group["kind"] + "-"
            for event_type in ("asgi", "sent"):
                for role in ("P", "D"):
                    group[role + "_" + event_type] = sum(
                        1
                        for e in logs
                        if e["action"] == event_type
                        and e["rid"].startswith(prefix)
                        and e["role"] == "api-" + role
                    )
            group["coverage"] = all(
                group[k] == group["attempts"]
                for k in ("P_asgi", "P_sent", "D_asgi", "D_sent")
            )
        save(self.work / "W5.json", report)
        return report

    async def offer(self, prompt):
        result = await self.client.post(
            self.urls["P"] + "/v1/completions",
            json=dict(
                model="inkling",
                prompt=prompt,
                max_tokens=1,
                temperature=0,
                return_token_ids=True,
                ignore_eos=True,
                kv_transfer_params=dict(do_remote_decode=True),
            ),
        )
        result.raise_for_status()
        reply = result.json()
        first = reply["choices"][0]["token_ids"]
        params = reply["kv_transfer_params"]
        if (
            len(first) != 1
            or params["remote_num_tokens"] != len(prompt)
            or not params["do_remote_prefill"]
        ):
            raise ValueError("incomplete P publication")
        return dict(
            model="inkling",
            prompt=prompt + first,
            temperature=0,
            max_tokens=8,
            return_token_ids=True,
            ignore_eos=True,
            kv_transfer_params=params,
            stream=True,
        )

    async def consume(self, body):
        got = []
        try:
            async with self.client.stream(
                "POST", self.urls["D"] + "/v1/completions", json=body
            ) as result:
                result.raise_for_status()
                async for line in self.proxy._data_lines(result):
                    if line == "data: [DONE]":
                        return {"success": len(got) == 8, "ids": got}
                    if line.startswith("data: "):
                        for choice in json.loads(line[6:])["choices"]:
                            got.extend(choice.get("token_ids") or [])
            raise RuntimeError("stream terminated without DONE")
        except Exception as exc:
            return {"success": False, "ids": got, "exception": exception_detail(exc)}

    def events(self, start):
        return sorted(
            (
                e
                for role in ("P", "D", "worker", "client")
                for e in lines(self.work / f"{role}.jsonl")
                if e["t"] >= start
            ),
            key=lambda x: x["t"],
        )

    async def settled(self, requests, start, timeout=60):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            ev = self.events(start)
            if all(
                sum(e["role"] == r and e["action"] == "free" for e in ev) == requests
                and any(
                    e["role"] == r
                    and e["action"] == "settled"
                    and e["free"] == e["initial"]
                    for e in ev
                )
                for r in ("P", "D")
            ):
                return
            await asyncio.sleep(0.03)
        raise TimeoutError("P or D did not return its pages")

    async def cancel(self, mode):
        start = time.monotonic_ns()
        prompt = read(HERE / "samples.json")[0]["prompt"]
        assert len(prompt) >= 4096
        save(self.work / "targets.json", {})
        pending = await self.rpc("D", "observe_read", True)
        if any(pending.values()):
            raise RuntimeError(f"outstanding requests {pending}")
        # Two 3072-token requests fit together in the measured 1024-block pool.
        # The observer touches just one handle. The sibling must finish on the same worker.
        jobs = {}
        summary = {}
        try:
            both = await asyncio.gather(
                self.offer(prompt[:3072]), self.offer(prompt[511:3583])
            )
            routes = {}
            for name, b in zip(("target", "sibling"), both, strict=True):
                src = b["kv_transfer_params"]["remote_request_id"]
                summary[name] = {"source": src}
                routes[src] = mode if name == "target" else name
            save(self.work / "targets.json", routes)
            for k, b in zip(summary, both, strict=True):
                jobs[k] = asyncio.create_task(self.consume(b))
            async with asyncio.timeout(65):
                target = jobs["target"]
                rid = None
                while not target.done():
                    if rid is None:
                        rid = next(
                            (
                                x["rid"]
                                for x in self.events(start)
                                if x["action"] == "received"
                                and x["source"] == summary["target"]["source"]
                            ),
                            None,
                        )
                    if rid and marker(rid).exists():
                        if mode == "http":
                            event("client", "close", rid=rid)
                            target.cancel()
                            break
                        if any(
                            x["action"] == "accepted" and x.get("rid") == rid
                            for x in self.events(start)
                        ):
                            target.cancel()
                            break
                    await asyncio.sleep(0.0002)
                for name, task in jobs.items():
                    try:
                        summary[name].update(await task)
                    except asyncio.CancelledError:
                        if name != "target" or not task.cancelled():
                            raise
                        summary[name]["cancelled"] = True
                await self.settled(2, start, 45)
                following = await self.offer(prompt[:4096])
                summary["successor"] = {
                    "source": following["kv_transfer_params"]["remote_request_id"],
                    **await self.consume(following),
                }
                await self.settled(3, start, 45)
        finally:
            for task in jobs.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*jobs.values(), return_exceptions=True)
            outstanding = await self.rpc("D", "observe_read", False)
            bundle = dict(
                request=summary,
                mode=mode,
                events=self.events(start),
                outstanding=outstanding,
            )
            save(self.work / f"{mode}-events.json", bundle)
        result = verify_case(**bundle)
        save(self.work / f"{mode}-result.json", result)
        return result
