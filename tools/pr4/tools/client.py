"""Reproducible, untimed API validation. The normal sampler is never overridden."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def dump(file, obj):
    file.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def rpc(url, method, *args):
    response = requests.post(
        url + "/collective_rpc",
        json=dict(method=method, args=list(args)),
        timeout=(10, 120),
    )
    if not response.ok:
        raise RuntimeError(response.text[:1400])
    return response.json()["results"]


def plan(n, lengths=9, outputs=6, depths=None, temp=0, seed=7, offset=0):
    rows = []
    for j in range(n):
        prompt = lengths[j] if isinstance(lengths, list) else lengths
        size = outputs[j] if isinstance(outputs, list) else outputs
        depth = depths[j] if isinstance(depths, list) else depths
        ids = [117 + ((offset + j) * 8191 + i * 691 + 73 * (i % 11)) % 18400 for i in range(prompt)]
        args = dict(
            prompt=ids,
            model="inkling",
            seed=seed + j,
            temperature=temp,
            max_tokens=size,
            ignore_eos=True,
            return_token_ids=True,
            stream=False,
            logprobs=1,
        )
        if depth is not None:
            args["vllm_xargs"] = dict(rlt_target_loops=depth)
        rows.append(args)
    return rows


def make_request(url, data, row):
    rid = row["request_id"]
    reply = requests.post(url + "/v1/completions", json=row, timeout=(10, 240))
    try:
        obj = reply.json()
        dump(data / (rid + ".out.json"), obj)
    except ValueError:
        (data / (rid + ".err")).write_text(reply.text)
        raise
    if not reply.ok:
        raise RuntimeError(f"{rid} HTTP {reply.status_code} {str(obj)[:700]}")
    ids = obj["choices"][0]["token_ids"]
    assert len(ids) == row["max_tokens"], (rid, ids)
    return ids


def wait_drain(url, timeout=40):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        resp = requests.get(url + "/metrics", timeout=6)
        resp.raise_for_status()
        cur = [
            float(s.split()[-1])
            for s in resp.text.splitlines()
            if s.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{"))
        ]
        if len(cur) == 2 and not any(cur):
            return
        time.sleep(0.15)
    raise TimeoutError("Requests not drained")


def wave(url, data, label, rows, *, detail=False, take=0, watch=True, gated=True):
    rows = [dict(r, request_id=f"v2{label}s{j:02d}") for j, r in enumerate(rows)]
    dump(data / (label + ".in.json"), rows)
    wait_drain(url)
    if watch:
        rpc(url, "qualify_watch", label, detail, take)
    gate = data / "admission.pause"
    ack = data / "ack.json"
    with ThreadPoolExecutor(max_workers=len(rows)) as pool:
        work = []
        try:
            if gated:
                ack.unlink(missing_ok=True)
                gate.touch(exist_ok=False)
            for row in rows:
                f = pool.submit(make_request, url, data, row)
                work.append(f)
                if gated:
                    until = time.monotonic() + 18
                    while time.monotonic() < until:
                        if ack.exists() and any(
                            row["request_id"] in x for x in json.loads(ack.read_text())
                        ):
                            break
                        if f.done():
                            f.result()
                            raise RuntimeError("Test admission gate bypassed")
                        time.sleep(0.006)
                    else:
                        raise TimeoutError(f"arrival not acknowledged {row['request_id']}")
        finally:
            if gated:
                gate.unlink(missing_ok=True)
        answers = [f.result() for f in work]
    wait_drain(url)
    dump(data / (label + ".ids.json"), answers)
    if watch:
        dump(data / (label + ".counts.json"), rpc(url, "qualify_watch", "OFF"))
    print("wave", label, len(rows), sum(map(len, answers)), flush=True)
    return answers


def execute(url, data, conf):
    profile = conf["profile"]
    var = conf["family"] == "var"
    gate = conf.get("watch_scheduler", True)
    watch = conf.get("watch", not conf.get("eager", False))

    def go(name, rows, **kwargs):
        return wave(
            url,
            data,
            name,
            rows,
            gated=kwargs.pop("gated", gate),
            watch=watch,
            **kwargs,
        )

    if profile == "smoke":
        go("smoke", plan(1, 13, 4))
        go("three", plan(3, 9, 5))
        go("five", plan(5, 9, 5), detail=True)
        if var:
            go("mix", plan(5, 9, 6, [1, 2, 3, 1, 2]))
        go("chunk", plan(1, 513, 4))
    else:
        from scenarios import suite

        suite(go, url, data, conf)
