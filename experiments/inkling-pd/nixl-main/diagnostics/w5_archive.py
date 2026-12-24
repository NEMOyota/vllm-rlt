"""Extract timing and HTTP counters from the retained one/F archive. Read-only."""

import argparse
import datetime
import hashlib
import json
import re
import tarfile
from pathlib import Path


def inspect(file):
    expected = "d101de992cdc4a2133e861e91930247f36867441133dee9b537ef7522d0afc38"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    key = "W5-c8-n64-0"
    archive = tarfile.open(file)

    def load(name):
        return archive.extractfile("runs/F/" + name).read().decode("utf-8")

    def rows(name):
        return [json.loads(line) for line in load(name + ".jsonl").splitlines()]

    schedule = rows("formal")
    case = next(x for x in schedule if x["key"] == key)
    requests = case["requests"]
    (bad,) = [q for q in requests if q["status"] == "FAIL"]
    assert (
        bad["j"] == 8
        and bad["ids"] == bad["events"] == []
        and not bad["handoff"]
        and not any(k in bad for k in ["p_return", "submit_stream", "reason"])
    )
    mono_to_utc = case["start_ns"] / 1e9 - bad["scheduled"]
    start = bad["start"]

    def fmt(t):
        return datetime.datetime.fromtimestamp(
            mono_to_utc + t, datetime.timezone.utc
        ).isoformat(timespec="microseconds")

    past = [x for x in requests if x.get("p_return", float("inf")) < start]
    assert len(past) == 8
    recent = [
        {
            "idx": x["j"],
            "return_utc": fmt(x["p_return"]),
            "age_ms": (start - x["p_return"]) * 1000,
            "finished_before_target": x["finish"] <= start,
        }
        for x in past
    ]
    first = min(x["finish"] for x in past)
    server = {}
    for role in ("P", "D"):
        sides = []
        for tag in ("before", "after"):
            lines = load(f"{role}-{tag}.prom").splitlines()
            counters = {
                x.split()[0]: float(x.split()[1])
                for x in lines
                if (
                    (
                        'handler="/v1/completions"' in x
                        and x.startswith(
                            (
                                "http_requests_total{",
                                "http_request_size_bytes_count",
                                "http_response_size_bytes_count",
                            )
                        )
                    )
                    or x.startswith(
                        (
                            "vllm:request_success_total{",
                            "vllm:request_generation_tokens_count{",
                            "vllm:prompt_tokens_total{",
                        )
                    )
                )
            }
            sides.append(counters)
        delta = {
            k: sides[1].get(k, 0) - sides[0].get(k, 0)
            for k in set(sides[0]) | set(sides[1])
        }
        normal = sum(
            v
            for k, v in delta.items()
            if k.startswith("http_requests_total") and 'status="2xx"' in k
        )
        other = sum(
            v
            for k, v in delta.items()
            if k.startswith("http_requests_total") and 'status="2xx"' not in k
        )
        raw = load(role + ".log").splitlines()
        near = [x for x in raw if re.search(r"14:22:(?:0[4-9]|1\d|2[0-4])", x)]
        server[role] = {
            "http_2xx": normal,
            "http_other": other,
            "metrics_delta": dict(sorted(delta.items())),
            "access_log_lines": sum("POST /v1/completions" in x for x in raw),
            "nearby_log_excerpt": [
                x
                for x in near
                if len(x) < 900
                and ("[loggers.py" in x or "[metrics.py" in x or "ERROR" in x)
            ],
        }
        assert normal == 1253 and other == 0
    stats = {x["name"]: x["roles"] for x in rows("metrics")}
    delta = {
        role: {k: round(v - stats["pre:" + key][role][k], 6) for k, v in vals.items()}
        for role, vals in stats[key].items()
    }
    assert (
        delta["P"]["request_success_total"]
        == delta["D"]["request_success_total"]
        == delta["D"]["nixl_xfer_time_seconds_count"]
        == 63
    )
    total = sum(len(x["requests"]) for x in schedule + rows("w-warmup"))
    assert total == 1254
    return dict(
        source_archive_sha256=expected,
        window=key,
        all_attempts_including_W_warmups=total,
        scope_http="before/after all formal windows and W warmups in this service. No per-request access log.",
        http=server,
        window_engine_deltas=delta,
        offered=len(requests),
        p_returns=sum("p_return" in x for x in requests),
        submitted_to_D=sum("submit_stream" in x for x in requests),
        completed=sum(x["status"] == "PASS" for x in requests),
        failure=bad,
        estimated_start_utc=fmt(start),
        since_first_completion_ms=(start - first) * 1e3,
        admission_to_failure_ms=1000 * (bad["finish"] - start),
        prior_returns=recent,
        minimum_successful_p_latency_ms=min(
            (x["p_return"] - x["start"]) * 1e3 for x in requests if "p_return" in x
        ),
        next_index_started_ms=1000 * (requests[9]["start"] - start),
        next_succeeded=requests[9]["status"] == "PASS",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    print(json.dumps(inspect(cli.parse_args().archive), indent=2))
