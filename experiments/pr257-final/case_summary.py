"""Extract compact, per-rank numerical evidence. All original data remain in each attempt."""

import argparse
import json
from pathlib import Path

import numpy as np
from verify_trace import cancellation, natural, plans, read, rows, widths


def first(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


def tensor_diff(left, right, subset=None):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        ak = {k for k in a.files if subset is None or subset(k)}
        bk = {k for k in b.files if subset is None or subset(k)}
        if not ak:
            raise ValueError("no comparable state tensors")
        missing = sorted(ak ^ bk)
        mismatch = []
        for k in sorted(ak & bk):
            x, y = a[k], b[k]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                mismatch.append(k)
        return dict(count=len(ak), missing=missing, different=mismatch)


def forced(data):
    tp = len(read(data / "ranks.json"))
    victims = rows(data / "preempt.jsonl")
    free, controls = [], []
    for r in rows(data / "preempt_test.jsonl"):
        temp = round(100 * r["temp"])
        matching = [v for v in victims if f"preempttest{temp}s" in v[0]]
        free.append(
            dict(
                temp=r["temp"],
                victims=matching,
                first_difference=[first(x, y) for x, y in zip(r["reference"], r["resumed"])],
            )
        )
        left_label, rlabel = f"{temp}-matched-resume", f"{temp}-physical-resume"
        for rank in range(tp):
            record = dict(rank=rank, temp=temp, missing_files=[])
            for prefix in ("history", "recompute-states"):
                paths = [data / f"{prefix}-{label}-r{rank}.npz" for label in (left_label, rlabel)]
                if all(p.is_file() for p in paths):
                    record[prefix] = tensor_diff(*paths)
                else:
                    record["missing_files"].extend(p.name for p in paths if not p.is_file())
            geom = [
                data / f"recompute-geometry-{label}-r{rank}.json" for label in (left_label, rlabel)
            ]
            record["prefill_geometry_equal"] = all(p.is_file() for p in geom) and read(
                geom[0]
            ) == read(geom[1])
            logs = [data / f"history-{label}-r{rank}.json" for label in (left_label, rlabel)]
            if all(p.is_file() for p in logs):
                samples = [
                    {
                        (j, i): (seed, ids, picked)
                        for j, i, seed, ids, _, picked, *_ in read(p)
                        if j < 3
                    }
                    for p in logs
                ]
                record["sample_rows"] = [len(s) for s in samples]
                record["rng_top2_choice_equal"] = samples[0] == samples[1]
            controls.append(record)
    return dict(free=free, matched=controls)


def prefix(data):
    import re

    values = {}
    for key in ("cold", "warm", "reuse"):
        txt = (data / f"{key}.metrics").read_text()
        hits = re.findall(r"^vllm:prefix_cache_hits_total(?:\{[^\n]*\})? ([\d.eE+-]+)", txt, re.M)
        if not hits:
            raise ValueError("prefix hit counter missing")
        values[key] = sum(map(float, hits))
    waves = rows(data / "prefix.jsonl")
    return dict(
        hits=values,
        increasing=values["warm"] > values["cold"],
        tokens_equal=len(waves) == 3 and waves[0]["ids"] == waves[1]["ids"] == waves[2]["ids"],
    )


def summarize(d):
    name = d.parent.parent.name.split("-tp")[0]
    if name == "width":
        if read(d / "ranks.json")[0]["enabled"]:
            return widths(d)
        return {str(n): len(plans(d, f"width{n}")) for n in (3, 5, 6, 7)}
    if name == "depth":
        reports = {}
        for label, out in rows(d / "depth_outputs.jsonl"):
            target = list(map(int, label.removeprefix("depth")))
            if len(out) != 3 or any(len(x) != 5 for x in out):
                raise ValueError(f"{label}: incomplete outputs")
            events = [r for r in plans(d, label) if not r["prefill"]]
            stages = {i: set() for i in range(3)}
            for r in events:
                for name in r["req"]:
                    i = int(name.split(label + "s")[1].split("-")[0])
                    if r["op"] == "core":
                        stages[i].add(r["depth"])
                    if target[i] < 3 and r["required"]:
                        raise ValueError(f"{label}: short request on required replay")
            if any(depths != set(range(target[i])) for i, depths in stages.items()):
                raise ValueError(f"{label}: observed core passes {stages}")
            required = sum(r["required"] for r in events)
            if label == "depth333" and not required:
                raise ValueError("missing positive full-depth control")
            reports[label] = dict(required=required, events=len(events), passes=target)
        if set(reports) != {"depth111", "depth222", "depth333", "depth123"}:
            raise ValueError("missing depth settings")
        return reports
    if name == "tp1":
        return dict(greedy=rows(d / "free.jsonl"), fixed=rows(d / "fixed.jsonl"))
    if name == "natural":
        return natural(d)
    if name == "forced":
        return forced(d)
    if name == "async-cancel":
        return cancellation(d)
    if name in ("prefix", "prefix-physical"):
        return prefix(d)
    if name == "cancel-free":
        a = rows(d / "replacement.jsonl")[-1]
        return dict(
            first_difference=[first(x, y) for x, y in zip(a["reference"], a["survivors"])],
            aborted=len(a["abort_ts"]),
            replacement_lengths=list(map(len, a["replacements"])),
            drain=a["metrics"],
        )
    if name == "cancel":
        a = {r["label"]: r for r in rows(d / "matched_cancel.jsonl")}
        return {
            k: {
                field: a[k + "abort"][field] == a[k + "natural"][field]
                for field in ("gate", "survivors", "replacement")
            }
            for k in ("free", "fixed")
        }
    raise ValueError(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("data", type=Path)
    print(json.dumps(summarize(p.parse_args().data), indent=2))
