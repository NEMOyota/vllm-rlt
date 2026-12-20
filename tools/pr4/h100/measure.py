"""Original HTTP chunk reader and latency accounting from the TP2 lab."""

import json
import math
import time

import requests

CLOCK = time.monotonic_ns


def one(url, row, idx, tag, gate):
    rid = f"tp257{tag}s{idx:03d}"
    r = dict(request_id=rid, ids=[], events=[], budget=row["max_tokens"])
    if gate is not None:
        gate.wait(timeout=90)
    r["start"] = CLOCK()
    try:
        with requests.post(
            url + "/v1/completions",
            json=dict(row, request_id=rid),
            headers={"X-Request-Id": rid},
            stream=True,
            timeout=(15, 360),
        ) as res:
            res.raise_for_status()
            for line in res.iter_lines(chunk_size=None):
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    break
                item = json.loads(line[6:])
                for c in item["choices"]:
                    if gate is None and c.get("finish_reason"):
                        r["finish"] = c["finish_reason"]
                    ids = c.get("token_ids")
                    if ids:
                        r["events"].append([CLOCK(), len(ids)])
                        r["ids"].extend(ids)
            else:
                raise RuntimeError("stream incomplete")
            if gate is None and not row["ignore_eos"]:
                if not 0 < len(r["ids"]) <= r["budget"] or (
                    len(r["ids"]) < r["budget"] and r.get("finish") != "stop"
                ):
                    raise ValueError("invalid natural stop")
            elif len(r["ids"]) != r["budget"]:
                raise ValueError("output length")
    except Exception as e:
        r["error"] = repr(e)
    r["end"] = CLOCK()
    return r


def quant(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    x = (len(xs) - 1) * p
    i = math.floor(x)
    return round(xs[i] + (xs[min(len(xs) - 1, i + 1)] - xs[i]) * (x - i), 5)


def metrics(requests):
    wall = (max(r["end"] for r in requests) - min(r["start"] for r in requests)) * 1e-9
    valid = [r for r in requests if "error" not in r]
    tokens = sum(len(r["ids"]) for r in valid)
    m = dict(
        requests=len(requests),
        failed=len(requests) - len(valid),
        output_tokens=tokens,
        wall_s=wall,
        output_tps=tokens / wall,
        completed_rps=len(valid) / wall,
    )
    columns = {k: [] for k in ("ttft", "tpot", "itl", "e2e")}
    merged = 0
    for r in valid:
        ev = r["events"]
        columns["ttft"].append((ev[0][0] - r["start"]) / 1e6)
        if len(r["ids"]) > 1:
            columns["tpot"].append((ev[-1][0] - ev[0][0]) / 1e6 / (len(r["ids"]) - 1))
        columns["e2e"].append((r["end"] - r["start"]) / 1e6)
        if any(n != 1 for t, n in ev):
            merged += 1
        else:
            columns["itl"].extend((b[0] - a[0]) / 1e6 for a, b in zip(ev, ev[1:]))
    m.update(
        merged_requests=merged,
        itl_requests=len(valid) - merged,
        itl_intervals=len(columns["itl"]),
    )
    for name, x in columns.items():
        for q in (50, 95, 99):
            m[f"{name}_p{q}_ms"] = quant(x, q / 100)
    return m
