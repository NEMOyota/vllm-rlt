"""Frozen Phase B waves. One streaming client per original request."""

import csv
import concurrent.futures as cf
import datetime as dt
import json
import math
import threading
import time
from pathlib import Path
from plan import KIT, write


def requests_for(wave, r):
    bank = json.loads((KIT / "history/inputs.json").read_text())["256"]

    def prompt(j, n):
        row = bank[j % 4]
        offset = (j // 4) * 13
        return ((row[offset:] + row[:offset]) * (1 + n // len(row)))[:n]

    if wave == "mixed8":
        pairs = zip(
            [32, 128, 256, 511, 512, 1023, 1025, 4096], [8, 32, 24, 16, 48, 32, 64, 128]
        )
        records = [(j, n, k, 0.0) for j, (n, k) in enumerate(pairs)]
    elif wave.startswith("dynamic"):
        records = [
            (j, 16 + 8 * (j % 4), 8 + (7 * j) % 25, 0.0)
            for j in range(int(wave.removeprefix("dynamic")))
        ]
    else:
        c = int(wave.removeprefix("azure"))
        rows = []
        with (KIT / "history/azure-first.csv").open() as f:
            for j, row in enumerate(csv.DictReader(f)):
                n, k = int(row["ContextTokens"]), int(row["GeneratedTokens"])
                if 1 <= n <= 1024 and 2 <= k <= 96:
                    rows.append(
                        (
                            j,
                            n,
                            k,
                            dt.datetime.fromisoformat(row["TIMESTAMP"][:26])
                            .replace(tzinfo=dt.timezone.utc)
                            .timestamp(),
                        )
                    )
        subset = rows[92 * (r + 1) : 92 * (r + 1) + c]
        if len(subset) != c:
            raise ValueError("incomplete frozen trace")
        first, last = subset[0][-1], subset[-1][-1]
        records = [
            (j, n, k, (t - first) / max(last - first, 1e-8)) for j, n, k, t in subset
        ]
    return [(j, prompt(j, n), k, offset) for j, n, k, offset in records]


def percentiles(values):
    if not values:
        return None
    a = sorted(values)

    def percentile(q):
        pos = (len(a) - 1) * q
        return a[math.floor(pos)] + (a[math.ceil(pos)] - a[math.floor(pos)]) * (pos % 1)

    return {
        k: percentile(q) * 1000 for k, q in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]
    }


def stats(rows):
    valid = [r for r in rows if r["ok"]]
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    n = sum(len(r["ids"]) for r in valid)
    ttft = []
    tpot = []
    itl = []
    e2e = []
    for r in valid:
        ts = r["times"]
        ttft.append(ts[0] - r["start"])
        if len(ts) > 1:
            tpot.append((ts[-1] - ts[0]) / (len(ts) - 1))
        itl.extend(b - a for a, b in zip(ts, ts[1:]) if not r["coalesced"])
        e2e.append(r["end"] - r["start"])
    return dict(
        requests=len(rows),
        failed=len(rows) - len(valid),
        failure_rate=1 - len(valid) / len(rows),
        actual_received_tokens=sum(len(r["ids"]) for r in rows),
        successful_tokens=n,
        input_tokens_sent=sum(r["input"] for r in rows),
        tok_s=n / span,
        req_s=len(valid) / span,
        ttft_ms=percentiles(ttft),
        tpot_ms=percentiles(tpot),
        itl_ms=percentiles(itl),
        e2e_ms=percentiles(e2e),
        coalesced=sum(r["coalesced"] for r in rows),
        wall_s=span,
    )


def window(url, wave, r, dest, timeout):
    import requests

    inputs = requests_for(wave, r)
    start = []
    barrier = threading.Barrier(
        len(inputs) + 1, action=lambda: start.append(time.monotonic())
    )

    def one(item):
        j, prompt, k, offset = item
        barrier.wait(timeout=30)
        time.sleep(max(0, start[0] + offset - time.monotonic()))
        row = dict(
            start=time.monotonic(),
            source_row=j,
            input=len(prompt),
            expected=k,
            offset=offset,
            ids=[],
            times=[],
            ok=False,
            coalesced=False,
        )
        try:
            body = dict(
                model="inkling",
                prompt=prompt,
                max_tokens=k,
                ignore_eos=True,
                temperature=0,
                request_id=f"{wave}r{r}s{j}",
                stream=True,
                stream_interval=1,
                return_token_ids=True,
            )
            with requests.post(
                url + "/v1/completions", json=body, stream=True, timeout=(10, timeout)
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(chunk_size=1):
                    if line == b"data: [DONE]":
                        row["ok"] = len(row["ids"]) == k
                        break
                    if line.startswith(b"data: "):
                        for choice in json.loads(line[6:]).get("choices", []):
                            ids = choice.get("token_ids") or []
                            row["ids"].extend(ids)
                            row["times"].extend([time.monotonic()] * len(ids))
                            row["coalesced"] |= len(ids) > 1
        except Exception as exc:
            row["error"] = str(exc)
        row["end"] = time.monotonic()
        return row

    with cf.ThreadPoolExecutor(len(inputs)) as pool:
        jobs = [pool.submit(one, item) for item in inputs]
        barrier.wait(timeout=30)
        rows = []
        with dest.with_suffix(".requests.jsonl").open("x", buffering=1) as raw:
            for done in cf.as_completed(jobs):
                row = done.result()
                print(json.dumps(row), file=raw)
                rows.append(row)
    rows.sort(key=lambda row: row["source_row"])
    result = stats(rows)
    write(dest, dict(round=r, wave=wave, summary=result, requests=rows))
    if result["failed"]:
        raise RuntimeError(f"failed requests in {dest}")
    return result


if __name__ == "__main__":
    import sys

    url, wave, r, dest, timeout = sys.argv[1:]
    window(url, wave, int(r), Path(dest), int(timeout))
