"""Where else did the same next token occur after the same prefix?

Only compare the exact prompt slot and the entire generated prefix. A different
prefix counts as unavailable even if the same ID appears at the target step.
Each row is one arm-pair contrast, so one slot shared by two pairs occurs twice.
"""

from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def process():
    records = read("raw/requests.csv")
    outputs = json.loads(
        gzip.decompress((ROOT / "checks/stable-outputs.json.gz").read_bytes())
    )
    requests = {
        (r["case"], int(r["index"]), r["arm"], int(r["round"])): r for r in records
    }
    data = {}
    for r in outputs:
        k = r["case"], r["index"], r["arm"], r["round"]
        assert k not in data
        assert requests[k]["status"] == r["status"] == "PASS"
        assert digest(r["ids"]) == requests[k]["out_sha256"]
        data[k] = r["ids"]
    summary = {}
    result = []
    for entry in read("raw/stable-differences.csv"):
        a, b = entry["arm"], entry["baseline"]
        if (a, b) not in {("G", "A"), ("F", "S")}:
            continue
        key = entry["case"], int(entry["idx"])
        pos = int(entry["first_different_position_0"])
        tokens = {arm: [data[(*key, arm, r)] for r in (1, 2, 3)] for arm in "AGSFH"}
        left, right = tokens[b][0], tokens[a][0]
        assert left[:pos] == right[:pos] and left[pos] != right[pos]
        assert all(digest(t) == entry["ref_sha"] for t in tokens[b])
        assert all(digest(t) == entry["test_sha"] for t in tokens[a])
        probe = dict(
            pair=a + "/" + b,
            case=key[0],
            index=key[1],
            first_0=pos,
            history_sha256=digest(left[:pos]),
            native=left[pos],
            plugin=right[pos],
        )
        c = summary.setdefault(probe["pair"], Counter())
        c["contrasts"] += 1
        for arm, xs in tokens.items():
            matched = [
                t[pos] if len(t) > pos and t[:pos] == left[:pos] else None for t in xs
            ]
            probe[arm] = " ".join("-" if t is None else str(t) for t in matched)
            if arm != "H":
                continue
            c["H_eligible"] += any(t is not None for t in matched)
            c["H_native"] += left[pos] in matched
            c["H_plugin"] += right[pos] in matched
            c["H_both"] += left[pos] in matched and right[pos] in matched
            c["H_full_native"] += left in xs
            c["H_full_plugin"] += right in xs
        result.append(probe)
    assert len(data) == 1230 and len(result) == 83
    return result, summary


if __name__ == "__main__":
    rows, totals = process()
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    print(json.dumps(totals, indent=2), file=sys.stderr)
