"""Optional offline check for the two original, private H100 result archives.

python tools/recheck_events.py JOINT.tgz PAIR.tgz
Uses the archived HTTP metric implementation (requests dependency). No server needed.
Only client timing and local request ordinals leave this script.
"""

import csv
import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path

from http_measure import metrics, quant

DATA = Path(__file__).resolve().parents[1] / "data"
HASHES = [
    "b20a1606b57c4ae67dd9786f5f3514320cabfac826ed6ca3bcb7e81a930664a0",
    "76614b51bc8751cf7649fc003895b52c41deb8bb9a48fcd03faa8440553f3058",
]


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(tar, filename):
    return json.load(tar.extractfile(filename))


def audit(i, archive, timings):
    folder = DATA / ("tp2", "retest")[i]
    tag = ("joint", "pair")[i]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == HASHES[i]
    windows = list(csv.DictReader((folder / "windows.csv").open()))
    lookup = {(x["phase"], x["arm"], x["workload"], int(x["rep"])): x for x in windows}
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        waves = read(tar, "h100/waves.json")
        plan = read(tar, "./runs/plan.json")
        assert plan["input_sha"] == digest(waves)
        assert plan == json.loads((folder / "plan.json").read_text())
        for service in plan["services"]:
            c = service["config"]
            for j, w in enumerate(c["names"]):
                for rep in range(3):
                    window = lookup.pop((c["phase"], c["arm"], w, rep))
                    wave = waves[w][rep % len(waves[w])]
                    jobs = wave["jobs"]
                    raw = read(tar, f"./runs/{c['label']}/p{rep + 1}w{j}.json")["raw"]
                    assert len(jobs) == len(raw) == int(window["requests"])
                    count += len(raw)
                    values = metrics(raw)
                    origin = min(item["start"] for item in raw)
                    for n, (job, item) in enumerate(zip(jobs, raw)):
                        ev = item["events"]
                        assert (
                            len(item["ids"])
                            == sum(e[1] for e in ev)
                            == job["max_tokens"]
                        )
                        if w not in (
                            "overlap",
                            "longfront",
                            "arrivals",
                            "pressure",
                            "Mixed-C8",
                        ):
                            continue
                        ok = len(ev) >= 8 and all(e[1] == 1 for e in ev)
                        start, first = item["start"], ev[0][0]
                        timings.append(
                            dict(
                                run=tag,
                                phase=c["phase"],
                                arm=c["arm"],
                                workload=w,
                                rep=rep,
                                request=n,
                                prompt=len(job["prompt"]),
                                output=len(item["ids"]),
                                client_order=1 + sum(r["start"] < start for r in raw),
                                start_ms=(start - origin) / 1e6,
                                lag_ms=(start - item["scheduled"]) / 1e6
                                if "scheduled" in item
                                else None,
                                ttft_ms=(first - start) / 1e6,
                                first_gap_ms=(ev[1][0] - first) / 1e6 if ok else None,
                                time_to_8_ms=(ev[7][0] - start) / 1e6 if ok else None,
                                e2e_ms=(item["end"] - start) / 1e6,
                            )
                        )
                    for group in ("short", "long"):
                        records = [
                            x
                            for job, x in zip(jobs, raw)
                            if (len(job["prompt"]) <= 256) == (group == "short")
                        ]
                        prefix = group + "_"
                        valid = [
                            x
                            for x in records
                            if len(x["events"]) >= 8
                            and all(e[1] == 1 for e in x["events"])
                        ]
                        values[prefix + "eligible"] = len(valid)
                        if records:
                            computed = metrics(records)
                            for key in (
                                "ttft_p50_ms",
                                "ttft_p95_ms",
                                "tpot_p95_ms",
                                "itl_p95_ms",
                                "e2e_p50_ms",
                                "e2e_p95_ms",
                            ):
                                values[prefix + key] = computed[key]
                        for key, a, b in [
                            ("firstgap", 1, 0),
                            ("early", 7, 0),
                            ("t8", 7, None),
                        ]:
                            samples = [
                                (
                                    x["events"][a][0]
                                    - (
                                        x["events"][b][0]
                                        if b is not None
                                        else x["start"]
                                    )
                                )
                                / 1e6
                                for x in valid
                            ]
                            for q in (50, 95):
                                values[f"{prefix}{key}{q}"] = quant(samples, q / 100)
                    for key, v in values.items():
                        got = window[key]
                        assert (v is None and not got) or (
                            v is not None
                            and got
                            and math.isclose(float(got), v, abs_tol=1.01e-5)
                        ), (tag, c["label"], w, rep, key, v, got)
        assert not lookup
    print(
        tag,
        len(windows),
        "windows,",
        count,
        "requests from verified archive",
        HASHES[i],
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit(__doc__)
    events = []
    for i, name in enumerate(sys.argv[1:]):
        audit(i, Path(name), events)
    path = DATA / "comparison" / "queue-timings.csv"
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=events[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)
    print(len(events), "redacted timing rows")
