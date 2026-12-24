"""Matched one-token-on-P client. No benchmark instrumentation in model forwards."""

import asyncio
import json
import re
import subprocess
import time

import httpx
from plan import SEQS, cfg, formals, get_plans, spec, warm
from proxy import generate

METRICS = [
    "nixl_xfer_time_seconds_sum",
    "nixl_xfer_time_seconds_count",
    "nixl_post_time_seconds_sum",
    "nixl_bytes_transferred_sum",
    "nixl_num_descriptors_sum",
    "num_preemptions_total",
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "request_success_total",
]


def save(path, data):
    with path.open("x") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)


def log(path, data):
    with path.open("a") as file:
        print(
            json.dumps(data, separators=(",", ":"), allow_nan=False),
            file=file,
            flush=True,
        )


def counts(text):
    return {
        k: sum(
            float(x)
            for x in re.findall(r"^vllm:" + k + r"(?:\{[^\n]*?\})?\s+([\d.eE+-]+)", text, re.M)
        )
        for k in METRICS
    }


def links(path):
    with path.open("x") as f:
        subprocess.run(
            ["nvidia-smi", "nvlink", "-gt", "d"],
            stdout=f,
            stderr=f,
            check=False,
            timeout=10,
        )


class Runner:
    def __init__(self, arm, work, urls, client):
        self.arm, self.work, self.urls, self.client = arm, work, urls, client
        self.plans = get_plans()
        self.native = spec(arm)[2]
        self.dual = spec(arm)[3]
        self.inventory = {}

    async def rpc(self, role, method, *args):
        response = await self.client.post(
            self.urls[role] + "/collective_rpc",
            json={"method": method, "args": list(args)},
            timeout=120,
        )
        if not response.is_success:
            raise RuntimeError(f"{role} {method}: {response.status_code} {response.text[:450]}")
        return response.json()["results"]

    async def inspect(self, tag):
        results = {r: (await self.rpc(r, "pd_inventory"))[0] for r in self.urls}
        save(self.work / (tag + ".json"), results)
        for role, row in results.items():
            t = cfg(self.arm, role)
            assert row["role"] == (
                "local" if self.dual else ("kv_producer" if role == "P" else "kv_consumer")
            ), row
            assert (
                row["passes"] == 3
                and not row["shared"]
                and row["core_layers"] == list(range(6, 18))
            ), row
            assert row["degree"] == 1 and row["rank"] == 0 and row["dtype"] == "torch.bfloat16", row
            assert (
                row["cache_views"] == 96
                and row["registration_regions"] == 8
                and len(row["groups"]) == 12
            ), row
            assert (
                row["budget"] == t["budget"]
                and row["blocks"] == t["blocks"]
                and not row["extensible"]
            ), row
            assert row["seqs"] == SEQS and row["tokens"] == 512 and row["chunked"], row
            assert not row["async_schedule"] and not row["prefix"] and row["device"] == [9, 0], row
            assert row["eager"] == t["eager"], row
            assert row["runner"] == (
                "vllm.v1.worker.gpu.model_runner" if self.native else "vllm_rlt.worker.model_runner"
            ), row
            if self.dual:
                assert row["kv_connector"] is None and row["scheduler"] == "LoopScheduler", row
            else:
                assert (
                    row["kv_connector"] == "NixlConnector"
                    and row["native_transport"] == "NixlPullConnector"
                ), row
                assert row["scheduler"] == (
                    "Scheduler"
                    if self.native
                    else "AuditScheduler"
                    if t["life"]
                    else "InklingNixlScheduler"
                ), row
            assert bool(row["padding"]) == t["pad"]
            if t["eager"]:
                assert not row["widths"] and not row["piecewise"] and not row["graphs"], row
                continue
            if t["widths"]:
                assert sorted(row["widths"]) == t["widths"], row
            if t["pw"]:
                assert sorted(row["native_pw"] if self.native else row["piecewise"]) == t["pw"], row
            if not self.native and not self.dual:
                assert row["isolated"], row
        assert results["P"]["groups"] == results["D"]["groups"]
        if tag == "effective":
            self.inventory = results
        else:
            for r, v in results.items():
                for k in (
                    "graphs",
                    "widths",
                    "piecewise",
                    "native_pw",
                    "groups",
                    "cache_views",
                    "blocks",
                ):
                    assert v[k] == self.inventory[r][k], (r, k)
        print(
            self.arm,
            tag,
            [(s, x["graphs"], x["widths"], x["piecewise"]) for s, x in results.items()],
            flush=True,
        )
        return results

    async def one(self, plan, local=False, endpoint="P"):
        tokens, events = [], []
        started = time.perf_counter()
        row = {
            "j": plan["index"],
            "ids": tokens,
            "events": events,
            "start": started,
            "status": "FAIL",
        }
        try:
            async for ids in generate(
                self.client,
                self.urls[endpoint],
                None if local or self.dual else self.urls["D"],
                plan["prompt"],
                plan["count"],
                plan.get("allow_eos", False),
                row,
            ):
                events.append([time.perf_counter(), len(ids)])
                tokens.extend(ids)
            if not (0 < len(tokens) <= plan["count"]) or (
                len(tokens) < plan["count"]
                and (not plan.get("allow_eos") or row.get("finish_reason") != "stop")
            ):
                raise ValueError(f"budget {plan['count']} but received {len(tokens)}")
            if not local and not self.dual and plan["count"] > 1 and events[0][1] != 1:
                raise ValueError("P did not return exactly one token")
            row["status"] = "PASS"
        except Exception as e:
            row["error"] = str(e)[:840]
            if isinstance(e, httpx.HTTPStatusError):
                try:
                    row["reason"] = (await e.response.aread())[:480].decode(errors="replace")
                except Exception:
                    pass
        row["finish"] = time.perf_counter()
        return row

    async def window(self, key, phase, local=False):
        spec = self.plans[key]
        assert spec["rate"] in (0, 4, 16)
        assert all(
            abs(p["arrival"] - (j / spec["rate"] if spec["rate"] else 0)) < 1e-9
            for j, p in enumerate(spec["requests"])
        )
        assert 1 <= spec["concurrency"] <= SEQS
        sem = asyncio.Semaphore(spec["concurrency"])

        async def limited(p):
            due = epoch + p["arrival"]
            if due > time.perf_counter():
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
            wake = time.perf_counter()
            async with sem:
                endpoint = "D" if self.dual and p["index"] % 2 else "P"
                row = await self.one(p, local, endpoint)
                row.update(
                    endpoint=endpoint,
                    scheduled=due,
                    wake=wake,
                    arrival=p["arrival"],
                    queue_ms=(row["start"] - due) * 1000,
                )
                return row

        t0 = time.time_ns()
        epoch = time.perf_counter()
        results = await asyncio.gather(*(limited(p) for p in spec["requests"]))
        t1 = time.time_ns()
        wall = max(r["finish"] for r in results) - min(r["start"] for r in results)
        total = sum(len(r["ids"]) for r in results if r["status"] == "PASS")
        bad = [r for r in results if r["status"] != "PASS"]
        result = dict(
            arm=self.arm,
            key=key,
            phase=phase,
            local=local or self.dual,
            start_ns=t0,
            end_ns=t1,
            elapsed=wall,
            offered_elapsed=max(r["finish"] for r in results) - epoch,
            rate=spec["rate"],
            requests=results,
            failed=len(bad),
            tps=total / wall,
        )
        log(self.work / (phase + ".jsonl"), result)
        print(
            self.arm,
            phase,
            "dual" if self.dual else ("local" if local else "pd"),
            key,
            len(results),
            len(bad),
            "fail",
            f"{total / wall:.2f} tok/s" if phase != "mock" else "offline only",
            flush=True,
        )
        if bad and (phase != "formal" or len(bad) == len(results)):
            raise RuntimeError({k: v for k, v in bad[0].items() if k not in ("ids", "events")})
        return results

    async def metric(self, tag):
        result = {}
        for role, url in self.urls.items():
            resp = await self.client.get(url + "/metrics", timeout=10)
            resp.raise_for_status()
            result[role] = counts(resp.text)
            if tag in ("before", "after", "start", "end"):
                (self.work / f"{role}-{tag}.prom").write_text(resp.text)
        log(
            self.work / "metrics.jsonl",
            dict(name=tag, at_ns=time.time_ns(), roles=result),
        )
        return result

    async def observe(self, key, local, detailed, force=None, check_rows=False):
        roles = ["P"] if local else ["P", "D"]
        tag = ("ref-" if local else "pd-") + key
        if force is not None:
            tag = "forced-" + tag
        armed = []
        reports = {}
        try:
            for r in roles:
                assert await self.rpc(
                    r,
                    "pd_observe",
                    True,
                    detailed,
                    not local and not self.native and len(self.plans[key]["requests"]) == 1,
                    force,
                    check_rows,
                ) == ["True"]
                armed.append(r)
            results = await self.window(key, "diagnostic", local)
        finally:
            for r in armed:
                reports[r] = (await self.rpc(r, "pd_observe", False))[0]
            save(self.work / f"{tag}.json", reports)
        return results, reports

    async def check_match(self, key, force=None):
        ref, local = await self.observe(key, True, True, force)
        trial, legs = await self.observe(key, False, True, force, not self.native)
        if force is not None:
            assert (
                ref[0]["ids"]
                == trial[0]["ids"]
                == [force] * self.plans[key]["requests"][0]["count"]
            )
        a = local["P"]["samples"]
        b = legs["P"]["samples"] + legs["D"]["samples"]
        tokens = ref[0]["ids"] == trial[0]["ids"]
        verdict = dict(
            case=key,
            force=force,
            tokens=tokens,
            matched_logits=sum(x == y for x, y in zip(a, b)),
            ref_logits=len(a),
            pd_logits=len(b),
            all_logits=bool(a and a == b),
        )
        if not self.native:
            p, d = legs["P"], legs["D"]
            assert not p.get("blocked") and not d.get("blocked"), (
                p.get("blocked"),
                d.get("blocked"),
            )
            assert len(p["transfers"]) == len(d["transfers"]) == 1
            source, target = p["transfers"][0], d["transfers"][0]
            assert (
                source["length"]
                == target["length"]
                == len(self.plans[key]["requests"][0]["prompt"])
            )
            sf, tf = source["fields"], target["fields"]
            verdict.update(
                owners=len(sf),
                effective_mismatch=[
                    k for k in sf if target["active"].get(k) != source["active"][k]
                ],
                page_mismatch=[
                    k for k in sf if target["sent_pages"].get(k) != source["sent_pages"][k]
                ],
                sampled_canary_pages=target["canary_pages"],
                exhaustive=target["exhaustive"],
                four_stream_owners=len(source["conv"]),
                mismatch=[k for k in sf if tf.get(k) != sf[k]],
                canary_regions=len(target["guard_before"] or {}),
                canaries=bool(
                    target["guard_before"] and target["guard_before"] == target["guard_after"]
                ),
                moved_blocks=sum(
                    x != y
                    for src, dst in zip(source["blocks"], target["targets"], strict=True)
                    for x, y in zip(src[-len(dst) :], dst, strict=True)
                ),
                first_d=legs["D"]["steps"][0],
            )
            assert sf.keys() == tf.keys() and len(sf) == 96
        log(self.work / "correctness.jsonl", verdict)
        print("MATCH", self.arm, verdict, flush=True)
        if not self.native:
            assert verdict["canaries"] and verdict["canary_regions"] == 8
            assert (
                not verdict["mismatch"]
                and not verdict["effective_mismatch"]
                and not verdict["page_mismatch"]
            )
            assert verdict["four_stream_owners"] == 48
            assert verdict["first_d"][0] == "prelude" and not verdict["first_d"][1]
            assert verdict["first_d"][2][0][1:3] == [source["length"], 1]
        if not tokens or (not self.native and not verdict["all_logits"]):
            print("NOTE: keep numerical difference against local execution", key, flush=True)
        return verdict

    async def routes(self):
        for n in [3, 5, 8, 32]:
            key = "route" + str(n)
            _, info = await self.observe(key, False, False)
            reads = [
                (b, t)
                for stats in info["D"].get("nixl_stats", [])
                for b, t in zip(stats["bytes_transferred"], stats["transfer_duration"], strict=True)
            ]
            print("ROUTE", key, len(reads), sum(x[0] for x in reads), flush=True)
            if not self.dual:
                assert len(reads) == n and all(b > 0 and t > 0 for b, t in reads), reads
            for role, r in info.items():
                t = cfg(self.arm, role)
                if t["eager"]:
                    continue
                if self.native:
                    path = "native/" if role == "D" else "native_pw/"
                    assert any(k.startswith(path) for k in r["counts"]), (role, key, r["counts"])
                elif n == 8:
                    assert any(k.startswith("run/") and k.endswith("/1") for k in r["counts"]), (
                        role,
                        key,
                        r["counts"],
                    )

    async def run(self):
        await self.inspect("effective")
        await self.metric("start")
        for key in ["smoke", "ws", "wl", "wc"]:
            if self.dual and len(self.plans[key]["requests"]) == 1:
                r = self.plans[key]["requests"][0]
                self.plans[key] = dict(
                    self.plans[key], concurrency=2, requests=[dict(r, index=i) for i in range(2)]
                )
            await self.window(key, "warmup")
        if self.arm == "lifecycle":
            from lifetime import exercise

            await exercise(self)
        elif self.arm.startswith("audit"):
            if not self.dual:
                for key in ["match32", "match65", "match128", "match512", "match513", "match4096"]:
                    await self.check_match(key)
                for key in ["match128", "match513"]:
                    await self.check_match(key, force=421)
                if not self.native:
                    for key in ["route3", "route5"]:
                        results, legs = await self.observe(key, False, True, 421, True)
                        assert all(r["ids"] == [421] * 20 for r in results)
                        for role, v in legs.items():
                            for row in v.get("row_guard", []):
                                assert all(row["checks"].values()), row
                await self.window("one", "diagnostic")
            await self.routes()
            from profiling import exercise

            await exercise(self)
        else:
            if not self.dual:
                _, info = await self.observe("route8", False, False)
                reads = sum(len(v["bytes_transferred"]) for v in info["D"].get("nixl_stats", []))
                assert reads == 8, (self.arm, reads)
            else:
                await self.window("route8", "diagnostic")
            await self.window("route", "warmup")
            await self.timed()
        await self.inspect("final")
        await self.metric("end")

    async def timed(self):
        links(self.work / "nvlink-before.txt")
        initial = await self.metric("before")
        exposures = completed = fail = expected = 0
        for key in formals(self.arm):
            extra = warm(key)
            if extra:
                await self.window(extra, "w-warmup")
                await self.metric("pre:" + key)
            batch = await self.window(key, "formal")
            await self.metric(key)
            exposures += len(batch)
            fail += sum(row["status"] != "PASS" for row in batch)
            completed += 1
            expected += sum(bool(row.get("handoff")) for row in batch)
            log(
                self.work / "counts.jsonl",
                dict(name=key, formal=completed, offered=exposures, failed=fail, expected=expected),
            )
        await asyncio.sleep(0.25)
        final = await self.metric("after")
        links(self.work / "nvlink-after.txt")
        delta = {k: final["D"][k] - initial["D"][k] for k in METRICS}
        print("TRANSFER", self.arm, exposures, fail, delta, flush=True)
        save(
            self.work / "measured.json",
            dict(
                completed=exposures - fail,
                failed=fail,
                formal=completed,
                metrics=delta,
                expected_formal_reads=expected,
            ),
        )
        assert completed == len(list(formals(self.arm)))
        assert (delta["nixl_bytes_transferred_sum"] > 0) == (not self.dual), delta


async def measure(arm, work, urls):
    async with httpx.AsyncClient(
        timeout=240,
        trust_env=False,
        limits=httpx.Limits(max_connections=80, max_keepalive_connections=64),
    ) as client:
        await Runner(arm, work, urls, client).run()
