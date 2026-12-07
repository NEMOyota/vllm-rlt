"""Evaluate evidence only from successful attempts of this run."""

import json
import re
from collections import defaultdict
from statistics import median
from plan import write
from validate import read, compare_files, complete_state, guards


def jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def matched_geometry(root, rank, label):
    rows = read(root / f"pad{label}-rank{rank}.json")["rows"]
    seen = set()
    for _, _, kind, v, *_ in rows:
        if kind != "stage" or any(s[4] for s in v[1]):
            continue
        op, spans, padded, mode, path = v
        for req, pos, _, depth, _ in spans:
            m = re.search(r"qualC(\d+)s0(?:-|$)", req)
            if not m:
                continue
            n = int(m[1])
            w = 4 if n == 3 else 8
            if (
                len(spans) != (n if label == "Padded" else w)
                or (padded or len(spans)) != w
                or path != "graph"
            ):
                raise ValueError(f"unmatched decode geometry {label} {n} {pos} {v}")
            seen.add((n, pos, op, depth))
    expected = {
        (n, pos, op, d)
        for n in (3, 5, 7)
        for pos in range(32, 36)
        for op, d in (
            ("prelude", 0),
            ("core", 0),
            ("core", 1),
            ("core", 2),
            ("coda", 2),
        )
    }
    if not expected.issubset(seen):
        raise ValueError("UNCOVERED matched-history path")


def compare_gate(gate, jobs, out):
    table = []

    def compare(label, a, b, pick=None, required=True):
        row = compare_files(a, b, pick)
        table.append(dict(label=label, required=required, **row))

    for eager in (True, False) if gate == "tp1" else (False,):
        dirs = {
            j["arm"]: p
            for j, p in jobs
            if j.get("eager", False) == eager and j.get("kind") != "sync"
        }
        for rank in range(1 if gate == "tp1" else 2):

            def file(arm, which):
                return dirs[arm] / f"{which}-r{rank}.npz"

            native = file("D", "native-Physical-states")
            complete_state(native, False)
            native_logits = file("D", "native-Physical")
            pick_sem = lambda k: ":layer" in k
            pick_logits = lambda k: k.endswith(":logits")
            control = "A" if gate == "tp1" else "B"
            ref = file(control, "padPhysical-states")
            complete_state(
                ref,
                vocab_size=read(dirs[control] / "effective-config.json")[rank][
                    "vocab_size"
                ],
            )
            compare(
                f"rank{rank} native physical KV/conv eager={eager}",
                ref,
                native,
                pick_sem,
            )
            compare(
                f"rank{rank} native physical logits eager={eager}",
                ref,
                native_logits,
                pick_logits,
            )
            compare(
                "upstream/head default",
                file("U", "padExact-states"),
                file("A", "padExact-states"),
            )
            if gate == "correctness":
                pad = file("C", "padPadded-states")
                complete_state(
                    pad,
                    vocab_size=read(dirs["C"] / "effective-config.json")[rank][
                        "vocab_size"
                    ],
                )
                sync = next(p for j, p in jobs if j.get("kind") == "sync")
                sync_pad = sync / f"padPadded-states-r{rank}.npz"
                complete_state(
                    sync_pad,
                    vocab_size=read(sync / "effective-config.json")[rank]["vocab_size"],
                )
                compare("sync C vs B matched physical", sync_pad, ref)
                guards(sync, rank)
                matched_geometry(sync, rank, "Padded")
                compare("C vs B matched physical", pad, ref)
                compare(
                    "C vs A natural shape",
                    pad,
                    file("A", "padExact-states"),
                    required=False,
                )
                compare(
                    "C vs B exact logical",
                    pad,
                    file("B", "padExact-states"),
                    required=False,
                )
                guards(dirs["C"], rank)
                matched_geometry(dirs["B"], rank, "Physical")
                matched_geometry(dirs["C"], rank, "Padded")
                npath = read(dirs["D"] / f"native-Physical-path-r{rank}.json")
                observed = {
                    (int(re.search(r"witness(\d+)s0", req)[1]), pos, physical)
                    for req, pos, _, physical in npath
                    if re.search(r"witness(\d+)s0(?:-|$)", req)
                }
                if not {
                    (n, pos, 4 if n == 3 else 8)
                    for n in (3, 5, 7)
                    for pos in range(32, 36)
                }.issubset(observed):
                    raise ValueError("UNCOVERED native matched geometry")
            elif not eager:

                def rank_steps(arm):
                    x = read(dirs[arm] / f"padExact-rank{rank}.json")
                    return [
                        (v[0], len(v[1]), v[2], v[-1])
                        for _, _, kind, v, *_rest in x["rows"]
                        if kind == "stage" and not any(s[4] for s in v[1])
                    ]

                u, c = rank_steps("U"), rank_steps("A")
                if (
                    not c
                    or c != u
                    or not any(w and w > n and path == "graph" for _, n, w, path in c)
                ):
                    raise ValueError(
                        "TP1 default padding regression or uncovered replay"
                    )
        if jsonl(dirs["U"] / "greedy.jsonl") != jsonl(dirs["A"] / "greedy.jsonl"):
            raise ValueError("upstream/default greedy outputs differ")
    write(out / (gate + "-comparisons.json"), table)
    if any(t["required"] and (t["missing"] or t["different"]) for t in table):
        raise ValueError("required matched state or logits differ; see comparison JSON")


def lifecycle(job, data):
    kind = job["kind"]
    if kind == "pressure":
        samples = jsonl(data / "pressure_metrics.jsonl")
        high_s = sum(
            min(2, max(0, b["at"] - a["at"]))
            for a, b in zip(samples, samples[1:])
            if min(a["kv"], b["kv"]) >= 0.9
        )
        if high_s < 60 or not (data / "pressure_extra_control.jsonl").is_file():
            raise ValueError("UNCOVERED high KV pressure")
        for rank in (0, 1):
            owners = read(data / f"reuse-r{rank}.json")
            slots, pages = defaultdict(set), defaultdict(set)
            for req, _, slot, loc, bs, _ in owners:
                slots[slot].add(req)
                if loc >= 0:
                    pages[loc // bs].add(req)
            if not all(any(len(ids) > 1 for ids in v.values()) for v in (slots, pages)):
                raise ValueError("UNCOVERED slot/page reuse")
        row = jsonl(data / "cancel.jsonl")[-1]
        if row["before"] != row["after"]:
            raise ValueError("post-cancel witness differs")
        write(
            data / "pressure-summary.json",
            dict(
                samples=len(samples),
                peak=max(x["kv"] for x in samples),
                high_pressure_observed_s=high_s,
                natural_preemptions=samples[-1]["preempt"] - samples[0]["preempt"],
                end=read_last(data / "pressure_end.jsonl"),
            ),
        )
    elif kind == "forced":
        natural = jsonl(data / "preempt_test.jsonl")
        victims = jsonl(data / "preempt.jsonl")
        if sorted(row["temp"] for row in natural) != [0, 0.85]:
            raise ValueError("UNCOVERED both preemption temperatures")
        for row in natural:
            tag = "preempttest" + str(round(row["temp"] * 100)) + "s"
            ids = {
                req
                for req, outputs, computed in victims
                if tag in req and outputs >= 5 and computed > 0
            }
            if (
                len(ids) != 3
                or any(
                    len(v) != 96 for seq in ("reference", "resumed") for v in row[seq]
                )
                or any(len(row[k]) != 3 for k in ("reference", "resumed"))
            ):
                raise ValueError(
                    "UNCOVERED three replay-safe preemption victims per temperature"
                )
            row["first_differences"] = [
                next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None)
                for x, y in zip(row["reference"], row["resumed"])
            ]
        write(data / "natural-comparison.json", natural)
        failures = []
        for temp in (0, 85):
            l = f"{temp}-matched-resume"
            r = f"{temp}-physical-resume"
            a = read(data / f"recompute-geometry-{l}.json")
            b = read(data / f"recompute-geometry-{r}.json")
            if a != b:
                failures.append([temp, "recompute geometry"])
            for pre in ("history", "recompute-states"):
                score = compare_files(
                    data / f"{pre}-{l}-r0.npz", data / f"{pre}-{r}-r0.npz"
                )
                if (
                    score["different"]
                    or score["missing"]
                    or score["count"] < (39 if pre == "history" else 181)
                ):
                    failures.append([temp, pre, score])

            def sample(label):
                return {
                    (j, i): (seed, ids, chosen)
                    for j, i, seed, ids, _, chosen, *_r in read(
                        data / f"history-{label}-r0.json"
                    )
                    if j < 3
                }

            if len(sample(l)) != 288 or sample(l) != sample(r):
                failures.append([temp, "RNG/sample rows"])
        write(
            data / "forced-summary.json",
            dict(victims=victims, matched_failures=failures),
        )
        if failures or any(
            i is not None for row in natural for i in row["first_differences"]
        ):
            raise ValueError(
                "forced-preemption divergence; see natural-comparison and forced-summary"
            )
    else:
        rows = {r["label"]: r for r in jsonl(data / "matched_cancel.jsonl")}
        for mode in ("free", "fixed"):
            a, b = [rows[mode + k] for k in ("abort", "natural")]
            if any(a[k] != b[k] for k in ("survivors", "replacement", "gate")):
                raise ValueError("cancel mismatch in matched " + mode)


def read_last(path):
    return jsonl(path)[-1]


def performance(jobs, out):
    groups = defaultdict(list)
    capacities = defaultdict(set)
    for job, data in jobs:
        cap = read(data / "capacity.json")
        capacities[job["budget"]].add(json.dumps(cap, sort_keys=True))
        if job.get("role") == "production-check":
            continue
        for mode in job.get("modes", [job["arm"]]):
            for w in job["waves"]:
                for r in job["rounds"]:
                    record = read(data / f"{mode}-r{r}-{w}.json")
                    if (w, r) != (record["wave"], record["round"]) or record["summary"][
                        "failed"
                    ]:
                        raise ValueError("invalid or incomplete measured window")
                    groups[job["budget"], w, mode].append(record["summary"])
    checks = []
    for shared, path in jobs:
        if shared.get("role") != "shared":
            continue
        w = shared["diagnostic"]
        for mode in shared["modes"]:
            other = next(
                p
                for j, p in jobs
                if j.get("role") == "production-check"
                and j["arm"] == mode
                and j["budget"] == shared["budget"]
            )

            def signature(p):
                record = read(p / f"{mode}-r0-{w}.json")
                tokens = sorted((x["source_row"], x["ids"]) for x in record["requests"])
                hist = read(p / f"paths-{mode}-{w}.json")
                return tokens, sorted((h["rank"], h["counts"]) for h in hist)

            replay, cold = signature(path), signature(other)
            shared_speed, cold_speed = [
                read(p / f"{mode}-r0-{w}.json")["summary"]["tok_s"]
                for p in (path, other)
            ]
            checks.append(
                dict(
                    arm=mode,
                    budget=shared["budget"],
                    wave=w,
                    round=0,
                    tokens_equal=replay[0] == cold[0],
                    paths_equal=replay[1] == cold[1],
                    shared_tok_s=shared_speed,
                    cold_tok_s=cold_speed,
                )
            )
            write(out / "shared-production-checks.json", checks)
            if replay != cold:
                raise ValueError(
                    "shared hook differs from cold production config: " + mode
                )
    results = []
    for budget, w, _ in sorted(groups):
        if any(x["budget"] == budget and x["wave"] == w for x in results):
            continue
        rows = {
            arm: groups[budget, w, arm] for arm in "ABCD" if (budget, w, arm) in groups
        }
        tok = {arm: median(v["tok_s"] for v in vals) for arm, vals in rows.items()}
        result = dict(
            protocol="same-pool research"
            if budget == "same-kv"
            else "shared-hook research"
            if any(j.get("role") == "shared" for j, p in jobs)
            else "independent startup",
            budget=budget,
            wave=w,
            rounds={k: len(v) for k, v in rows.items()},
            median_tok_s=tok,
        )
        for arm in "ABD":
            if arm in rows and "C" in rows:
                result["C_over_" + arm] = tok["C"] / tok[arm]
                for metric in ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"):
                    for percentile in ("p95", "p99"):
                        vectors = [
                            [v[metric][percentile] for v in rows[k] if v[metric]]
                            for k in ("C", arm)
                        ]
                        if all(vectors):
                            result[f"C_minus_{arm}_{metric}_{percentile}"] = median(
                                vectors[0]
                            ) - median(vectors[1])
        results.append(result)
    if any(len(v) != 1 for k, v in capacities.items() if k != "memory"):
        raise ValueError(
            "fixed KV geometry or logical capacity differs across measured services"
        )
    write(out / "performance-summary.json", results)
    return results


def compare_preemption(selected, out):
    sides = {j["arm"]: p for j, p in selected if j.get("kind") == "forced"}
    results = []
    for t in (0, 85):
        for ending in ("uninterrupted", "resume"):
            left = f"{t}-physical-{ending}"
            right = f"{t}-matched-{ending}"
            record = dict(temp=t, ending=ending)

            def sample(side, label):
                return {
                    (j, i): (seed, ids, chosen)
                    for j, i, seed, ids, _, chosen, *_ in read(
                        sides[side] / f"history-{label}-r0.json"
                    )
                    if j < 3
                }

            a, b = sample("A", left), sample("C", right)
            record["first_sampling_divergence"] = next(
                (list(k) for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)),
                None,
            )
            record["matched_count"] = len(a) == len(b) == 288
            for prefix in ("history", "recompute-states"):
                record[prefix] = compare_files(
                    sides["A"] / f"{prefix}-{left}-r0.npz",
                    sides["C"] / f"{prefix}-{right}-r0.npz",
                )
            record["prefill_match"] = read(
                sides["A"] / f"recompute-geometry-{left}.json"
            ) == read(sides["C"] / f"recompute-geometry-{right}.json")
            results.append(record)
    write(out / "cross-arm-preemption.json", results)
    if any(
        not x["matched_count"]
        or not x["prefill_match"]
        or x["first_sampling_divergence"] is not None
        or any(
            x[s]["different"]
            or x[s]["missing"]
            or x[s]["count"] < (39 if s == "history" else 181)
            for s in ("history", "recompute-states")
        )
        for x in results
    ):
        raise ValueError("divergent or unmatched forced preemption evidence")
