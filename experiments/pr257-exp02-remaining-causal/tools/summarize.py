"""Summarize original comparisons by causal arm, keeping free-generation and bounded tests separate."""

import collections
import csv
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def make_report(case):
    acceptance = load(case / "acceptance.json")
    pairs = []
    for record in acceptance["pairs"]:
        dirname = case / record["pair"]
        first = load(dirname / "first.json")
        data = list(csv.DictReader((dirname / "operators.csv").open()))
        hit = None
        if first:
            f = first[0]
            records = [
                v
                for v in data
                if (int(v["stage"]), int(v["layer"]), v["op"])
                == (f["stage"], f["layer"], f["op"])
            ]
            hit = dict(stage=f["stage"], layer=f["layer"], op=f["op"], per_rank={})
            for rank in sorted(set(v["rank"] for v in records)):
                a = [v for v in records if v["rank"] == rank]
                hit["per_rank"][rank] = dict(
                    request_positions=[[v["request"], int(v["pos"])] for v in a],
                    neq=sum(int(v["neq"]) for v in a),
                    total=sum(int(v["n"]) for v in a),
                    max_abs=max(float(v["max_abs"]) for v in a),
                    nan=sum(int(v["nan"]) for v in a),
                    inf=sum(int(v["inf"]) for v in a),
                )
        pairs.append(
            dict(
                pair=record["pair"],
                entry_hashes_match=record["common_prestate"],
                observations=len(data),
                unequal=record["unequal"],
                first=hit,
            )
        )
    refs = acceptance["references"]
    oracle = load(case / "historical-current-state-check.json")
    history = load(case / "lifecycle.json")
    rec = load(case / "recovery-live.json")["summary"]
    result = dict(
        pairs=pairs,
        replicas=load(case / "repeatability.json"),
        isolation=dict(
            all_observed_forbidden_bytes=acceptance["forbidden_bytes"],
            padding_tail_slots=acceptance["padding_slots_valid"],
        ),
        historical_checkpoint=dict(
            matched=sum(x["neq"] == 0 for x in oracle), total=len(oracle)
        ),
        victim_recovery=rec,
        evictions=dict(
            witnesses=len(refs),
            ids=sorted(
                set(str(x["victim"]).split("qualC8s")[-1].split("-")[0] for x in refs)
            ),
        ),
        free_first_token_difference=history["first_token_difference"],
    )
    (case / "causal-summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    make_report(Path(sys.argv[1]))
