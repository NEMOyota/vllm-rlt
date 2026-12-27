"""Recompute the diagnostic summaries and compare per-request histories from the two rank traces.

Usage: python3 cohort_check.py supplemental
where supplemental is the directory extracted from cohort.tgz.
"""
import csv
from collections import defaultdict
import hashlib

import json
from pathlib import Path
from statistics import median
import sys

from measure292 import sha, stats
from collect import save

def read(path):
    return json.loads(path.read_bytes())


def trial(folder, tag, work):
    client = read(folder / f"{tag}.json")
    trace = read(folder / "queued" / f"{tag}-0.json")
    assert trace == read(folder / "queued" / f"{tag}-1.json")
    records = client["raw"]
    assert len(records) == len(work) == 128
    rows = []
    sequence = []
    output = []
    sampled = [[] for _ in records]
    running = hashlib.sha256()
    prefixes = []
    for idx, step in enumerate(trace):
        key = step["op"], step["depth"], step["width"], step["rows"]
        sequence.append(key)
        running.update(json.dumps(key).encode())
        prefixes.append(running.hexdigest())
        if step["op"] == "coda":
            for r, start, n, isprefill in step["rows"]:
                predicted_index = start + n - len(work[r]["prompt"])
                if predicted_index >= 0:
                    assert predicted_index == len(sampled[r]), (r, predicted_index, sampled[r])
                    sampled[r].append(idx)
    # Measured the same generation schedule independent of whether some Core calls re-used inputs.
    fingerprint = hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
    for r, (d, task) in enumerate(zip(records, work, strict=True)):
        assert r == d["index"] and len(d["ids"]) == task["max_tokens"] == len(sampled[r])
        assert d["done"] and not d.get("error") and d["http"] == 200
        assert d["prompt"] == len(task["prompt"])
        rows.append(d if client["mode"] == "free" else dict(d,start=client["release"]))
        output.append(d["ids"])
    return fingerprint, prefixes, sampled, output, stats(rows)


def run(folder, plan):
    scores, matched, differences = [], [], []
    summary = defaultdict(lambda: defaultdict(int))
    table = {}
    details = {}
    totals = []
    for arm in "ABCX":
        f = folder / "out" / arm
        if not (f / "completed.json").exists():
            continue
        assert sha(plan) == read(f / "control.json")["work"]
        data = read(f / "completed.json")
        assert len(data)==16
        for item in data:
            tag = item["tag"]
            key = arm, tag
            shape, stamps, idx, tokens, checks = trial(f, tag, plan["jobs"])
            assert shape == item["ranks"][0]["shape"] == item["ranks"][1]["shape"]
            assert checks == item["stats"]
            if not item["warm"]:
                details[key] = shape, stamps, idx, tokens
                table[key] = item["mode"], checks
            totals.append(dict(arm=arm,mode=item["mode"],tag=tag,warm=item["warm"],requests=checks["complete"],
                               tokens=checks["output_tokens"],merged=checks["merged_requests"],
                               itl=checks["itl_intervals"],jit=len(item["jit"]),checked=1))
    assert table
    pairs = list(csv.DictReader((folder / "reports" / "pairs.csv").open()))
    for pair in pairs:
        first, second = pair["pair"]
        k1, k2 = (first, pair["left"]), (second, pair["right"])
        mode = pair["mode"]
        assert mode == table[k1][0] == table[k2][0]
        g1, t1, pos1, seq1 = details[k1]
        g2, t2, pos2, seq2 = details[k2]
        eq=g1==g2
        assert eq == (pair["matched"] == "True")
        count = summary[pair["pair"], mode]
        count["paired_trials"]+=1
        count["identical_trace_pairs"]+=eq
        delta = next((i for i,(a,b) in enumerate(zip(t1,t2)) if a!=b),min(len(t1),len(t2)))
        changed=0
        for i, (a, b) in enumerate(zip(seq1, seq2, strict=True)):
            assert len(a)==len(b)
            n = len(a)
            first_diff = next((j for j,(v,w) in enumerate(zip(a,b,strict=True)) if v!=w), n)
            same_until = next((j for j in range(n) if pos1[i][j]>=delta or pos2[i][j]>=delta),n)
            count["seq"]+=1
            count["full_history"]+=same_until==n
            count["token_prefixes_matched"]+=min(first_diff+1,same_until)
            count["all_positions"]+=n
            count["forks_same_prefix"]+=first_diff<same_until
            count["forks"]+=first_diff<n
            if first_diff<n:
                changed+=1
                differences.append(dict(pair=pair["pair"],mode=mode,left=k1[-1],right=k2[-1],rid=i,
                                        first_token=first_diff,first_changed_group=delta,
                                        token_group_left=pos1[i][first_diff],token_group_right=pos2[i][first_diff],
                                        same_geometry_through_coda=first_diff<same_until))
        assert changed==int(pair["mismatches"])
        if first != second:
            for metric in ["ttft_p50_ms","tpot_p95_ms","itl_p95_ms","e2e_p95_ms","first_gap_p95_ms","output_tps"]:
                x, y = table[k1][1][metric],table[k2][1][metric]
                scores.append(dict(pair=pair["pair"],mode=mode,tag=k1[-1],geometry_eq=eq,
                                   metric=metric,before=x,after=y,pct=100*(y/x-1)))
    for pair, mode in summary:
        matched.append(dict(pair=pair,mode=mode,**summary[pair,mode]))
    results = []
    for a, g, k in sorted({(r["pair"],r["mode"],r["metric"]) for r in scores}):
        obs = [r for r in scores if (r["pair"],r["mode"],r["metric"])==(a,g,k)]
        for subset, rows in [("all",obs),("identical", [r for r in obs if r["geometry_eq"]])]:
            if not rows:
                continue
            before=median(r["before"] for r in rows)
            after=median(r["after"] for r in rows)
            results.append(dict(pair=a,mode=g,metric=k,subset=subset,n=len(rows),before=before,after=after,
                                 ratio_of_medians_pct=100*(after/before-1),
                                 min_pct=min(r["pct"] for r in rows),max_pct=max(r["pct"] for r in rows)))
    out = folder / "reports"
    for name, rows in (("history-match",matched),("history-forks",differences),
                       ("intervals",scores),("interval-summary",results),("recount",totals)):
        save(out/(name+".csv"),rows)
    print("Requests, token counts from both ranks",sum(r["requests"] for r in totals),sum(r["tokens"] for r in totals))
    print("Metric discrepancies 0 on",len(totals),"waves")
    print("Forks with the same geometry",sum(r["forks_same_prefix"] for r in matched))
    print("Corresponding token positions",sum(r["token_prefixes_matched"] for r in matched))


if __name__ == "__main__":
    run(Path(sys.argv[1]), read(Path(__file__).with_name("work.json"))["Dynamic-C128"])

