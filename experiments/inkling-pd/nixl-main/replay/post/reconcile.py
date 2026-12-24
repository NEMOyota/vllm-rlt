"""Reconcile precommitted runs. A row cannot enter a comparison twice.

Inputs are private run directories copied from the volume and the original verified
w2 kit. This process reads all formally recorded requests, including G surplus rows.
It never edits raw data or synthesizes a completion marker for an interrupted job.
"""

from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from collections import defaultdict
from reduce import (
    read,
    dump,
    table,
    lines,
    aggregate,
    compare,
    equipment,
    gpu_rows,
    summarize,
    telemetry,
    PRIMARY,
    RATIOS,
)
from transfers import extract
from generation import pair_results

PRIMARY_ARMS = ("G", "A", "F", "S", "H")
SET_ORDER = {"w2": "G", "one": "AFSH", "final": "HSFAG"}
EXPECTED_SHA = {
    "w2": "a914ddee6b023cdf9f2ffb1abee582ec2f5f5855c643a62fa9ba6962bf56270e",
    "one": "beb997f46d8b95a96931efe234fa2cc9d821af5c18987aabb4fb3b2153756386",
    "final": "cc1dff400278bff44ecc9a330a4747a213c45323f66e690bd27b99afd9ad5bee",
}


def intended(run, arm, keys):
    assert arm in SET_ORDER[run]
    if run == "w2":
        return keys[:68]
    if run == "one":
        return keys[:28]
    return [
        k
        for k in keys
        if k.startswith("W") and int(k.split("-")[-1]) >= (2 if arm == "G" else 1)
    ]


def select(key):
    return key.startswith("W") or key.endswith("-0")


def load_csv(p):
    if p.exists():
        with p.open() as f:
            return list(csv.DictReader(f))
    return []


def total(records, field):
    return sum(r.get(field, 0) or 0 for r in records)


def gate_summary(paired):
    tests = {}
    for ref, a in PRIMARY:
        cohort = [
            r
            for r in paired
            if r["ref"] == ref and r["arm"] == a and r["case"].startswith("W")
        ]
        if not cohort:
            continue
        fields = {
            k: sum(
                bool(r["n_pass"] is not None and (r[k + "_pct"] or 0) >= 95.0)
                for r in cohort
            )
            for k in RATIOS
        }
        tests[a + "/" + ref] = dict(
            complete=sum(r["threshold_status"] != "INCOMPLETE" for r in cohort),
            incomplete=[
                r["case"] for r in cohort if r["threshold_status"] == "INCOMPLETE"
            ],
            missed=sum(r["threshold_status"] == "FAIL" for r in cohort),
            scored_metrics=5
            * sum(r["threshold_status"] != "INCOMPLETE" for r in cohort),
            rows=sum(r["threshold_status"] == "PASS" for r in cohort),
            gate=sum(fields.values()),
            each=fields,
            round_measurements_over_95=sum(
                sum(r[k + "_rounds95"] for k in RATIOS) for r in cohort
            ),
        )
    return tests


def check_sha(s):
    return hashlib.sha256(s.read_bytes()).hexdigest()


CLEAN_FIRST_G = "2ea89371ff57a06565126213c0e877e387e0a5b45633dc4f5749a94607859cea"


def scope_keys(run, arm, keys, replay=False):
    ordered = intended(run, arm, keys)
    return [k for k in ordered if select(k)] if replay else ordered


def session_check(kit, prev, top, replay=False):
    canonical = Path(__file__).with_name("original-plan.json")
    assert check_sha(canonical) == EXPECTED_SHA["w2"]
    m = read(canonical)
    seals = dict(EXPECTED_SHA, w2=CLEAN_FIRST_G) if replay else EXPECTED_SHA
    for label, ref in prev.items():
        assert check_sha(ref / "matrix.json") == seals[label], label
        other = read(ref / "matrix.json")
        for k in (
            "roles",
            "plans",
            "head",
            "pin",
            "blocks",
            "budget",
            "seqs",
            "conditions",
        ):
            assert other[k] == m[k], (label, k)
        for key in [
            "scripts/measure.py",
            "scripts/proxy.py",
            "scripts/nixl_match.py",
            "model.sha256",
            "vllm-source.sha256",
        ]:
            assert check_sha(ref / key) == check_sha(kit / key)
        for path in (kit / "vllm_rlt").rglob("*.py"):
            assert check_sha(ref / path.relative_to(kit)) == check_sha(path)
        for arm in SET_ORDER[label]:
            expected = scope_keys(label, arm, m["formal"][arm], replay)
            actual = other["formal"][arm]
            assert actual[: len(expected)] == expected
            if replay or label != "w2":
                assert expected == actual
    return m


def main(root, ident, dest, complete, overrides=None, replay=False):
    # An override can only supply replacement paths for scripted restarts that have
    # the same expected plan and all assigned rows. It cannot drop failed requests.
    assert not overrides
    kits = {"w2": root / "w2-kit", "one": root / "one-kit", "final": root / "final-kit"}
    available = {k: p for k, p in kits.items() if (p / "matrix.json").exists()}
    kit = kits["w2"]
    sys.path.insert(0, str(kit / "scripts"))
    from plan import get_plans, PIN, CANDIDATE, digest

    m = session_check(kit, available, root, replay)
    seals = dict(EXPECTED_SHA, w2=CLEAN_FIRST_G) if replay else EXPECTED_SHA
    plans = get_plans()
    assert all(m["plans"][k]["hash"] == digest(p) for k, p in plans.items())
    dest.mkdir(exist_ok=True, parents=True)
    ledger = []
    records = []
    reqs = []
    spare = []
    spare_req = []
    markers = []
    configs = []
    combined = defaultdict(list)
    seen = set()
    ready = set()
    evs = {}
    warm_log = []
    with tempfile.TemporaryDirectory(prefix="pd261-index-") as temp:
        tmp = Path(temp)
        view = tmp / "one-copy"
        for tag, arms in SET_ORDER.items():
            runs = root / (ident + "-" + tag) / "unpacked" / "runs"
            if not runs.is_dir():
                continue
            for arm in arms:
                d = runs / arm
                if not (d / "formal.jsonl").exists():
                    continue
                assert (
                    tag in available
                    and (
                        root / (ident + "-" + tag) / "parts" / (arm + ".verified")
                    ).exists()
                )
                assert (tag == "w2" and not replay) or (d / "complete.json").exists(), (
                    tag,
                    arm,
                )
                v = read(d / "version.json")
                assert v["plan"] == seals[tag] and v["arm"] == arm
                assert v["commit"] == (PIN if arm in ("A", "S") else CANDIDATE)
                assert v["formals"] == read(kits[tag] / "matrix.json")["formal"][arm]
                t = telemetry(d)
                gpu = gpu_rows(d / "gpu.csv")
                assert len(gpu) > 0
                gdata = read(d / "effective.json")
                if arm in evs:
                    for side in ("P", "D"):
                        for k in [
                            "runner",
                            "scheduler",
                            "widths",
                            "piecewise",
                            "native_pw",
                            "blocks",
                            "budget",
                            "dtype",
                            "groups",
                            "graphs",
                            "cache_views",
                            "registration_regions",
                            "padding",
                            "async_schedule",
                            "rank",
                            "reach",
                        ]:
                            assert gdata[side].get(k) == evs[arm][side].get(k), (arm, k)
                evs[arm] = gdata
                for h in equipment(d, arm):
                    configs.append(dict(session=tag, **h))
                xrows = []
                accepted = 0
                with (d / "formal.jsonl").open("rb") as src:
                    for ordinal, line in enumerate(src, 1):
                        w = json.loads(line)
                        k = w["key"]
                        assert w["arm"] == arm and w["phase"] == "formal"
                        assert (
                            (arm, k) not in seen
                            and k in t
                            and len(w["requests"]) == len(plans[k]["requests"])
                        )
                        seen.add((arm, k))
                        xrows.append(k)
                        row, flat = summarize(w, t.get(k), gpu, plans[k])
                        use = select(k)
                        hdr = dict(
                            session=tag,
                            source_line=ordinal,
                            plan_sha256=m["plans"][k]["hash"],
                        )
                        (records if use else spare).append(dict(**hdr, **row))
                        (reqs if use else spare_req).extend(
                            dict(session=tag, **x) for x in flat
                        )
                        ledger.append(
                            dict(
                                **hdr,
                                arm=arm,
                                key=k,
                                selected=use,
                                row_sha256=hashlib.sha256(line).hexdigest(),
                                status="kept" if use else "extra-G-control",
                            )
                        )
                        if use:
                            accepted += 1
                            (view / arm).mkdir(exist_ok=True, parents=True)
                            with (view / arm / "formal.jsonl").open("ab") as out:
                                out.write(line)
                assert xrows == scope_keys(tag, arm, m["formal"][arm], replay), (
                    tag,
                    arm,
                    xrows[-2:],
                )
                assert [s["name"] for s in lines(d / "counts.jsonl")] == xrows
                warmup = list(lines(d / "w-warmup.jsonl"))
                assert [w["key"] for w in warmup] == [
                    "warm-" + x.rsplit("-", 1)[0] for x in xrows if x.startswith("W")
                ]
                for x in warmup:
                    assert not x["failed"] and len(x["requests"]) == 8
                    warm_log.append(
                        dict(
                            session=tag,
                            arm=arm,
                            key=x["key"],
                            requests=8,
                            elapsed=x["elapsed"],
                            tokens=sum(len(q["ids"]) for q in x["requests"]),
                            failures=x["failed"],
                        )
                    )
                markers.append(
                    dict(
                        session=tag,
                        arm=arm,
                        actual=len(xrows),
                        kept=accepted,
                        extra=len(xrows) - accepted,
                        planned=len(v["formals"]),
                        complete_marker=(d / "complete.json").exists(),
                        plan=v["plan"],
                        code=v["commit"],
                        hash=check_sha(d / "formal.jsonl"),
                    )
                )
                ready.add((tag, arm))
            if any(tag == t for t, _ in ready):
                csvdir = tmp / tag
                with contextlib.redirect_stdout(io.StringIO()):
                    extract(runs, csvdir, kit)
                for f in csvdir.glob("*.csv"):
                    for r in load_csv(f):
                        combined[f.stem].append(dict(session=tag, **r))
        with contextlib.redirect_stdout(io.StringIO()):
            pair_results(view, dest, kit)
    for key, rows in combined.items():
        # Per-launch counters include the warmups between first and last windows.
        if key in ("transfers", "offered-rates"):
            for r in rows:
                r["selected"] = select(r["key"])
        table(dest / (key + ".csv"), rows)
    table(dest / "resources.csv", configs)
    table(dest / "provenance.csv", markers)
    table(dest / "warmups.csv", warm_log)
    table(dest / "window-index.csv", ledger)
    table(dest / "extra-g-windows.csv", spare)
    table(dest / "extra-g-requests.csv", spare_req)
    table(dest / "windows.csv", records)
    table(dest / "requests.csv", reqs)
    cells = aggregate(records)
    paired = compare(cells, records)
    for (a, k), base in cells.items():
        if not k.startswith("W"):
            base["scope"] = "one_window_reference"
            base["tps_cv"] = None
        else:
            base["scope"] = "main"
    for pair in paired:
        if not pair["case"].startswith("W"):
            pair.update(threshold_status="REFERENCE_ONLY", n_pass=None)
    table(dest / "cells.csv", cells.values())
    pairs = [p for p in paired if p["case"].startswith("W")]
    table(dest / "w-comparison.csv", pairs)
    table(dest / "comparison.csv", paired)
    table(dest / "controls.csv", [p for p in paired if not p["case"].startswith("W")])
    table(
        dest / "coverage.csv",
        [
            {
                k: r.get(k)
                for k in (
                    "arm",
                    "session",
                    "key",
                    "offered",
                    "completed",
                    "failed",
                    "merged",
                    "itl_valid",
                    "itl_samples",
                    "itl_coverage_pct",
                    "expected_reads",
                    "reads",
                    "read_covered",
                    "samples0",
                    "samples1",
                )
            }
            for r in records
        ],
    )
    credit = {}
    for a in PRIMARY_ARMS:
        rs = [r for r in records if r["arm"] == a]
        if not rs:
            continue
        tx = [r for r in combined["transfers"] if r["arm"] == a and r["selected"]]
        assert len(tx) == len(rs)
        credit[a] = dict(
            windows=len(rs),
            w=sum(r["case"].startswith("W") for r in rs),
            expected=total(rs, "expected_reads"),
            observed=total(rs, "reads"),
            ctrl_discrepancies=sum(not r.get("read_covered") for r in rs),
            byte_and_count_matches=sum(t["expected_matches"] == "True" for t in tx),
            predicted=sum(int(t["group_predicted_bytes"]) for t in tx),
            measured=total(rs, "read_bytes"),
            preemptions=total(rs, "preemptions"),
            successful=total(rs, "completed"),
            failed=total(rs, "failed"),
            merged=total(rs, "merged"),
            itl_streams=total(rs, "itl_valid"),
            output_tokens=total(rs, "tokens"),
        )
    expect = {(t, a) for t, aa in SET_ORDER.items() for a in aa}
    status = dict(
        complete=ready == expect,
        scope="clean-replay" if replay else "archived-run",
        missing=sorted(expect - ready),
        arms=sorted(evs),
        windows=len(records),
        w_windows=sum(r["case"].startswith("W") for r in records),
        raw_windows_including_extra=len(ledger),
        extra_g=len(spare),
        extra_g_offered=len(spare_req),
        extra_g_failed=total(spare, "failed"),
        offered=len(reqs),
        completed=total(records, "completed"),
        failed=total(records, "failed"),
        tokens=total(records, "tokens"),
        credits=credit,
        vs=gate_summary(pairs),
    )
    dump(dest / "verification.json", status)
    print(
        status["windows"],
        "selected windows.",
        status["offered"],
        "requests.",
        status["failed"],
        "failures.",
        status["extra_g"],
        "G surplus.",
        sorted(ready),
    )
    if complete:
        assert (
            status["complete"]
            and len(ledger) == (280 if replay else 306)
            and len(spare) == (0 if replay else 26)
            and len(records) == 280
            and len(reqs) == 16190
        )
        assert status["w_windows"] == len(warm_log) == 210
        assert {(r["arm"], r["key"]) for r in records} == {
            (a, k) for a in PRIMARY_ARMS for k in m["formal"][a] if select(k)
        }
        assert len(pairs) == 14 * len(PRIMARY)
        assert all(
            v["windows"] == (3 if k.startswith("W") else 1)
            for (_, k), v in cells.items()
        )
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("ident")
    p.add_argument("dest", type=Path)
    p.add_argument("--complete", action="store_true")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Use only with the clean 42-window G launch. The archived G launch had 26 extra control rows.",
    )
    args = p.parse_args()
    main(
        args.root.resolve(),
        args.ident,
        args.dest.resolve(),
        args.complete,
        replay=args.replay,
    )
