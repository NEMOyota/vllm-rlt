"""Extract historical W3/W4 publication metrics from the original P1-09 JSONs, offline."""

import argparse
import json
from pathlib import Path

from benchmarks.incremental_prefix_hash import BASE, save
from benchmarks.p109_publication import ENTRIES

CANDIDATE = "7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b"


def extract_case(folder, case):
    def load(name):
        return json.loads((folder / name).read_text())

    manifest = load("manifest.json")
    if manifest["revisions"] != {"A": BASE, "B": CANDIDATE}:
        raise ValueError(f"{folder}: historical revisions differ")
    summary = load("summary.json")[case]
    arms = {}
    for arm in "AB":
        counts = load(f"{case}-counts-{arm}.json")
        times = load(f"{case}-time-{arm}.json")
        c, t = (r["stages"]["target"]["publication"] for r in (counts, times))
        if c != summary["target"][arm]["counts"] or t != summary["target"][arm]["times"]:
            raise ValueError(f"{case}-{arm}: summary differs from raw target")
        rows = {
            name: dict(
                hashes=c.get(name, {}).get("hashes", 0),
                count_run_outer_calls=c.get(name, {}).get("calls", 0),
                time_run_outer_calls=t.get(name, {}).get("calls", 0),
                wall_ms=t.get(name, {}).get("wall_ns", 0) / 1e6,
            )
            for name in ENTRIES
        }
        arms[arm] = dict(
            entries=rows,
            publication_hashes=sum(r["hashes"] for r in rows.values()),
            publication_ms=sum(r["wall_ms"] for r in rows.values()),
            lookup_hashes=c.get("lookup", {}).get("hashes", 0),
            card=times["card"],
            visible=times["visible"],
            ttft_p50_ms=times["result"]["ttft_p50_ms"],
            output_tok_s=times["result"]["output_tok_s"],
        )
    return dict(status=summary["status"], revisions=manifest["revisions"], arms=arms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True, help="one machine's directory containing W3/ and W4/"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {case: extract_case(args.root / case, case) for case in ("W3", "W4")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result)
    print(args.out)


if __name__ == "__main__":
    main()
