"""Reconstruct token plans from the archived client and check every completed window."""

import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
hist = root / "tools/experiments/h100-tp2-qualification/history"
data = json.loads((hist / "inputs.json").read_text())["256"]


def prompt(j, n):
    row = data[j % 4]
    offset = (j // 4) * 13
    return ((row[offset:] + row[:offset]) * (1 + n // len(row)))[:n]


azure = []
for pos, row in enumerate(csv.DictReader((hist / "azure-first.csv").open())):
    length, n = int(row["ContextTokens"]), int(row["GeneratedTokens"])
    if 1 <= length <= 1024 and 2 <= n <= 96:
        azure.append(
            (pos, datetime.datetime.fromisoformat(row["TIMESTAMP"][:26]).timestamp(), length, n)
        )


def manifest(case, c, rep):
    if case == "azure":
        sub = azure[92 * (rep + 1) : 92 * (rep + 1) + c]
        return [
            (prompt(pos, l), n, (t - sub[0][1]) / max(sub[-1][1] - sub[0][1], 1e-8))
            for pos, t, l, n in sub
        ]
    if case == "fixed":
        return [(prompt(j, 128), 32, None) for j in range(c)]
    if case == "mixed":
        return [
            (prompt(j, l), n, None)
            for j, (l, n) in enumerate(
                zip([32, 128, 256, 511, 512, 1023, 1025, 4096], [8, 32, 24, 16, 48, 32, 64, 128])
            )
        ]
    if case == "dynamic":
        return [(prompt(j, 16 + 8 * (j % 4)), 8 + 7 * j % 25, None) for j in range(c)]
    raise ValueError(case)


summary = {}
checks = []
for p in sorted((root / "serving").glob("*/windows.jsonl")):
    nwin = 0
    requests = 0
    tokens = 0
    for line in p.read_text().splitlines():
        w = json.loads(line)
        k = w["case"], w["c"], w["rep"]
        m = manifest(*k)
        assert [n for _, n, _ in m] == [len(x["ids"]) for x in w["requests"]], (p, k)
        assert all(sum(n for _, n in x["arrives"]) == len(x["ids"]) for x in w["requests"])
        d = hashlib.sha256(json.dumps(m, separators=(",", ":")).encode()).hexdigest()
        assert summary.setdefault(str(k), d) == d
        if w["rep"] >= 0:
            nwin += 1
            requests += len(m)
            tokens += sum(n for _, n, _ in m)
    checks.append(
        dict(instance=p.parent.name, formal_windows=nwin, requests=requests, output_tokens=tokens)
    )
(root / "reports/workload-verification.json").write_text(
    json.dumps(
        dict(
            checks=checks,
            planned_request_hashes=summary,
            note="Prompt IDs and target Azure offsets reconstructed from shared frozen client, not wire-captured. Actual arrival timestamps remain in raw windows.",
        ),
        indent=2,
    )
)
