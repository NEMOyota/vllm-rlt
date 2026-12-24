"""Cross-reference the two stable PD comparisons against all five original arms.

From the original unpacked campaign root run this script and redirect stdout
to stable-outputs.json.gz. Retain generated IDs only. No prompt text.
"""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys


def rows(name):
    with (base / "summary" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


base = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
idx = {
    (r["session"], r["arm"], int(r["source_line"])): r
    for r in rows("window-index.csv")
    if r["selected"] == "True"
}
records = {
    (r["session"], r["arm"], r["key"], int(r["index"])): r for r in rows("requests.csv")
}
selected = [
    (r["case"], int(r["idx"]))
    for r in rows("stable-differences.csv")
    if r["arm"] + r["baseline"] in {"FS", "GA"}
]
assert len(selected) == 83
output = []
for sess, arm in sorted({key[:2] for key in idx}):
    name = "028sri0m6w8x66" + ("" if sess == "initial" else "-" + sess)
    path = base / name / "unpacked" / "runs" / arm / "formal.jsonl"
    with path.open("rb") as stream:
        for lineno, data in enumerate(stream, 1):
            index = idx.get((sess, arm, lineno))
            if not index:
                continue
            assert sha(data) == index["row_sha256"]
            row = json.loads(data)
            case, rep = row["key"].rsplit("-", 1)
            for j, req in enumerate(row["requests"]):
                if (case, j) not in selected:
                    continue
                link = records[sess, arm, row["key"], j]
                assert req["j"] == j and int(rep) + 1 == int(link["round"])
                assert req["status"] == link["status"]
                if req["status"] == "PASS":
                    assert identity(req["ids"]) == link["out_sha256"]
                output.append(
                    dict(
                        session=sess,
                        arm=arm,
                        case=case,
                        index=j,
                        round=int(rep) + 1,
                        ids=req["ids"],
                        status=req["status"],
                    )
                )
assert len(output) == len(set(selected)) * 15
sys.stdout.buffer.write(
    gzip.compress(json.dumps(output, separators=(",", ":")).encode(), mtime=0)
)
