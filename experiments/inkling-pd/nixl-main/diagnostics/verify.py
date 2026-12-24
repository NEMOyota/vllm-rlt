"""Recompute correctness.json from retained artifacts. No GPU, network or pytest needed."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import gzip
import math
from pathlib import Path
import statistics
import sys
from xml.etree import ElementTree

from cross_arm import process

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "qualification"))
from quality import verify_case  # noqa: E402

HEAD = "df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba"
UPSTREAM = "22e334ebfae753d77e1c81b03bc8cc7e4c4234ca"
H100 = "59f7df4b0b79c5cd16333c4e059cc67dbb60b81d"


def read(name):
    return json.loads((BASE / name).read_bytes())


def rows(name):
    with (BASE / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def checks():
    out = {}
    src = BASE / "checks/cpu"
    identity = (src / "identity").read_text().splitlines()
    assert identity[0] == HEAD and identity[2] == UPSTREAM
    exits = {x.stem: int(x.read_text()) for x in src.glob("*.exit")}
    assert len(exits) == 11 and not any(exits.values())
    out["process_exit"] = exits
    tests = {}
    for name in ("full", "pd"):
        suite = ElementTree.parse(src / (name + ".xml")).find("testsuite")
        assert suite is not None
        nums = {
            k: int(suite.get(k)) for k in ("tests", "errors", "skipped", "failures")
        }
        nums["passed"] = nums["tests"] - sum(
            nums[k] for k in ("errors", "skipped", "failures")
        )
        assert not (nums["errors"] or nums["failures"])
        tests[name] = {
            (x.get("classname"), x.get("name"))
            for x in suite.iter("testcase")
            if x.find("skipped") is None
        }
        assert len(tests[name]) == nums["passed"]
        out[name] = nums
    assert tests["pd"] < tests["full"]
    assert out["full"]["passed"] == 979 and out["full"]["skipped"] == 231
    groups = Counter()
    for r in rows("checks/cpu/coverage.csv"):
        mod = r["module"][:-3].replace("/", ".")
        num = sum(
            c == mod and name.split("[")[0] == r["test"] for c, name in tests["pd"]
        )
        assert int(r["cases"]) == num > 0
        groups[r["scope"]] += num
    assert sum(groups.values()) == out["pd"]["passed"] == 134
    assert "no issues found in 34" in (src / "mypy.log").read_text()
    assert (BASE / "checks/old-mypy.txt").read_text().count(": error:") == 7
    out.update(
        pd_is_subset=True,
        scopes=groups,
        code_tree=identity[1],
        local_ci_scope="PASS",
        remote_ci="NOT RUN on this head",
        mypy_ci_scope_clean_files=34,
    )
    return out


def metrics():
    timed = rows("raw/windows.csv")
    req = rows("raw/requests.csv")
    controls = [r for r in timed if not r["case"].startswith("W")]
    assert len(timed) == 280 and len(controls) == 70
    assert len(rows("raw/extra-g-windows.csv")) == 26
    idx = {
        (r["session"], r["arm"], r["key"]): r
        for r in rows("raw/window-index.csv")
        if r["selected"] == "True"
    }
    assert len(idx) == len(timed)
    requests = defaultdict(list)
    for r in req:
        requests[r["session"], r["arm"], r["key"]].append(r)
    assert set(idx) == set(requests)
    cells = defaultdict(list)
    for w in timed:
        k = (w["session"], w["arm"], w["key"])
        assert idx[k]["plan_sha256"] == w["plan_sha256"]
        rs = requests[k]
        assert sorted(int(r["index"]) for r in rs) == list(range(int(w["offered"])))
        assert sum(r["status"] == "PASS" for r in rs) == int(w["completed"])
        assert sum(int(r["tokens"]) for r in rs) == int(w["tokens"])
        assert math.isclose(
            int(w["tokens"]) / float(w["wall_s"]), float(w["tps"]), rel_tol=1e-9
        )
        if w["case"].startswith("W"):
            cells[w["arm"], w["case"]].append(w)
    assert len(cells) == 70
    assert all(sorted(int(r["round"]) for r in c) == [1, 2, 3] for c in cells.values())
    checks = ("tps", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95")
    med = {
        (a, c): {
            k: statistics.median(float(r[k]) for r in rs) for k in (*checks, "e2e_p95")
        }
        for (a, c), rs in cells.items()
    }
    for r in rows("raw/cells.csv"):
        if (r["arm"], r["case"]) in med:
            for k, value in med[r["arm"], r["case"]].items():
                assert math.isclose(float(r[k]), value, rel_tol=1e-10)
    acc = {}
    for arm, ref in (("G", "A"), ("F", "S"), ("F", "H")):
        data = [
            r
            for r in rows("raw/w-comparison.csv")
            if (r["arm"], r["ref"]) == (arm, ref)
        ]
        assert len(data) == 14
        full, partial, rates = [], [], []
        hits = Counter()
        low = 0
        for r in data:
            c = r["case"]
            missing = any(int(w["failed"]) for a in (ref, arm) for w in cells[a, c])
            assert missing == (r["threshold_status"] == "INCOMPLETE")
            if missing:
                assert c == "W5-c8-n64" and arm == "F"
                partial.append(c)
                continue
            count = 0
            for key in checks:
                before, after = med[ref, c][key], med[arm, c][key]
                score = 100 * (after / before if key == "tps" else before / after)
                assert math.isclose(score, float(r[key + "_pct"]), rel_tol=1e-11)
                if key == "tps":
                    rates.append(score)
                    low += int(r["tps_rounds95"]) < 3
                if score >= 95:
                    count += 1
                    hits[key] += 1
            assert count == int(r["n_pass"])
            assert (count == 5) == (r["threshold_status"] == "PASS")
            if count == 5:
                full.append(c)
        acc[arm + "/" + ref] = dict(
            scored=len(rates),
            incomplete=partial,
            passed_all_five=full,
            passed_metrics=sum(hits.values()),
            total_metrics=5 * len(rates),
            passed_by_metric=hits,
            throughput_ratio_median_pct=statistics.median(rates),
            faster_than_reference=sum(t > 100 for t in rates),
            cells_with_a_round_below_95=low,
        )
    launch = read("launches.json")
    assert launch["window_checks"] == 280 and len(launch["launches"]) == 38
    assert all(r["argv"] and r["recorded_environment"] for r in launch["launches"])
    totals = {
        key: sum(int(r[key]) for r in timed)
        for key in ("offered", "completed", "tokens", "failed")
    }
    assert totals == {
        "offered": 16190,
        "completed": 16189,
        "tokens": 6303848,
        "failed": 1,
    }
    t = [
        r
        for r in rows("raw/transfers.csv")
        if r["arm"] in ("G", "F") and r["selected"] == "True"
    ]
    assert len(t) == 112 and all(
        r["expected_matches"] == "True"
        and float(r["actual_bytes"]) == float(r["group_predicted_bytes"])
        for r in t
    )
    reads = sum(int(float(r["read_count"])) for r in t)
    assert reads == 6475
    return dict(
        timed=280,
        w_series=210,
        controls=70,
        excluded_prior_G=26,
        **totals,
        rlt_reads=reads,
        groups=acc,
        launch_records=38,
        W4_by_arm_ms_and_tps={arm: med[arm, "W4-c32-n64"] for arm in "HFSAG"},
    )


def h100():
    canary = read("checks/life2-canary.json")
    assert canary["case"] == "match513" and canary["exhaustive"] and canary["canaries"]
    assert (
        canary["moved_blocks"] == 66
        and canary["sampled_canary_pages"] == 958
        and canary["canary_regions"] == 8
    )
    assert (
        not canary["mismatch"]
        and not canary["effective_mismatch"]
        and not canary["page_mismatch"]
    )

    data = rows("raw/guards/owner-digests.csv")
    by_case = Counter((r["arm"], r["probe"]) for r in data)
    assert len(by_case) == 16 and set(by_case.values()) == {96}
    assert len({(r["arm"], r["probe"], r["name"]) for r in data}) == 1536
    assert all(
        r["source_page_sha"] == r["target_page_sha"]
        and r["source_page_sha"]
        and all(r[k] == "True" for k in ("effective", "fields", "pages"))
        for r in data
    )
    guards = [r for r in rows("raw/guards/row-guards.csv") if int(r["dummy"])]
    assert sum(int(r["visits"]) for r in guards) == 178
    assert all(
        r["arm"] == "F" and r["slot_guard"] == r["checks"] == r["fields"] == "True"
        for r in guards
    )
    state = [r for r in rows("raw/guards/state-check.csv") if r["arm"] in ("G", "F")]
    assert len(state) == 16 and all(
        r["canaries"] == r["state_ok"] == r["matched_p_frontier"] == "True"
        for r in state
    )
    life = read("raw/lifetime/lifetime.json")
    assert life["outstanding"] == 0
    assert {k for k, v in life["tests"].items() if v == "BLOCKED"} == {"abort", "http"}
    prof = read("profiles/trace-validation.json")
    assert (
        len(rows("profiles/profile-files.csv"))
        == prof["aligned_and_valid"]
        == prof["mode_ok"]
        == 72
    )
    assert prof["requests"] == len(rows("profiles/profile-windows.csv")) == 40
    records = read("raw/guards/matched-summary.json")
    out = {}
    for key in (
        "A-local A-pd",
        "S-local S-pd",
        "G-local G-pd",
        "F-local F-pd",
        "S-pd F-pd",
        "A-pd G-pd",
    ):
        result = records[key]
        case = [
            r
            for r in rows("raw/guards/matched-positions.csv")
            if r["pair"] == key and r["generated_step"] != ""
        ]
        assert len(case) == result["equal_history_calls"] == 64
        assert sum(r["hash_equal"] == "True" for r in case) == result["same_hash"]
        assert sum(r["ref_top"] == r["test_top"] for r in case) == result["same_top1"]
        out[key] = {
            k: result[k] for k in ("equal_history_calls", "same_hash", "same_top1")
        }
    return dict(
        state_handoffs=16,
        small_pool_canary=canary,
        owner_digests=len(data),
        padded_visits=178,
        graph_canaries="Sampled across all registered regions in the 16384-block pool. Separate 1024-block canary case.",
        control_logits=out,
        profiles=prof,
        lifecycle=life["tests"],
        allocator_replay=read("raw/lifetime/allocator-replay.json"),
    )


def dram():
    out = {}
    for suffix in ("-direct", ""):
        rows = read("checks/read/read-cancel-final" + suffix + ".json")
        assert rows[0]["memory"] == "DRAM" and rows[0]["processes"] == 2
        assert len(rows[-1]["freed_once"]) == 12 and set(
            rows[-1]["freed_once"].values()
        ) == {1}
        for mode in ("http", "scheduler"):
            ev = [r for r in rows if r["case"] == mode]
            (a,) = [r["time_ns"] for r in ev if r["action"] == "accepted"]
            after = [r for r in ev if r["action"] == "after_abort"]
            assert (
                len(after) == 1
                and after[0]["time_ns"] > a
                and after[0]["state"][mode + "-target"] == "PROC"
            )
            polls = [
                r
                for r in ev
                if r["action"] == "native_poll" and r["rid"] == mode + "-target"
            ]
            assert any(p["value"] == "PROC" and p["time_ns"] < a for p in polls)
            assert any(p["value"] == "PROC" and p["time_ns"] > a for p in polls)
            assert polls[-1]["value"] == "DONE"
            if mode == "http":
                assert any(
                    r["action"] == "client_closing_stream" and r["time_ns"] < a
                    for r in ev
                )
            assert [
                (r["verified"], r["canary"], r["outstanding"])
                for r in ev
                if r["action"] == "native_drain"
            ] == [(12, 84, 0), (8, 88, 0)]
            (close,) = [r for r in ev if r["action"] == "closed"]
            assert (
                close["free"] == close["initial"] == [35, 35]
                and close["outstanding"] == 0
            )
            if not suffix:
                result = verify_case(**read(f"checks/read/{mode}-events.json"))
                assert result == read(f"checks/read/{mode}-result.json")
                assert result["status"] == "PASS" and result["reused"]
                out[mode] = result
    return dict(
        transport="NIXL 1.5.2, UCX TCP loopback, two processes, host DRAM",
        direct="PASS",
        observer=out,
        native_gpu_overlap="BLOCKED",
        model="Synthetic worker receipts. No accelerator kernels.",
        no_pending_reads=True,
    )


def w5():
    rec = gzip.decompress((BASE / "checks/w5/one-F-line24.jsonl.gz").read_bytes())
    (anchor,) = [
        r
        for r in rows("raw/window-index.csv")
        if r["session"] == "one" and r["arm"] == "F" and r["source_line"] == "24"
    ]
    assert sha256(rec).hexdigest() == anchor["row_sha256"]
    item = json.loads(rec)
    assert item["key"] == anchor["key"] == "W5-c8-n64-0"
    (bad,) = [r for r in item["requests"] if r["status"] != "PASS"]
    assert bad == read("checks/w5/w5.json")["failure"]
    frozen = json.loads(
        gzip.decompress(
            (BASE / "replay/shared/plans/community-ids.json.gz").read_bytes()
        )
    )
    inputs = rows("checks/w-inputs.csv")
    assert len(inputs) == 14 and frozen["W5-c8-n64"] == read(
        "qualification/w5-ids.json"
    )
    for group in inputs:
        data = frozen[group["case"]]
        assert len(data) == int(group["requests"])
        assert (
            sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
            == group["prompt_token_ids_sha256"]
        )

    w = read("checks/w5/w5.json")
    assert w["failure"]["j"] == 8 and w["failure"]["error"] == ""
    assert (
        w["offered"] == 64
        and w["p_returns"] == w["submitted_to_D"] == w["completed"] == 63
    )
    assert all(
        v["http_2xx"] == 1253 and v["http_other"] == 0 for v in w["http"].values()
    )
    (missed,) = [r for r in rows("raw/requests.csv") if r["status"] != "PASS"]
    assert [
        missed[k]
        for k in (
            "arm",
            "case",
            "round",
            "index",
            "first_response_seen",
            "stream_submitted",
        )
    ] == ["F", "W5-c8-n64", "1", "8", "False", "False"]
    abc = read("checks/w5/C8.json")["cases"]
    assert [r["completed"] for r in abc] == [64, 63, 64]
    assert abc[1]["missing_from_application"] == {"P": [8], "D": [8]}
    assert abc[1]["target"]["exceptions"][0]["type"] == "httpx.ReadError"
    assert (
        read("checks/w5/bench-before.json")["rows"] == 2
        and read("checks/w5/bench-after.json")["rows"] == 4
    )
    return dict(
        window=w["window"],
        index_0=8,
        original_status="FAIL",
        scored_pair="INCOMPLETE",
        phase="No P response, no D submit, aggregate P application counts one short",
        loopback_64_under_controlled_timing=[64, 63, 64],
        bench_idle_policy="PASS",
        original_exception_type=None,
        interpretation="A pooled connection race reproduces this signature. The original exception type was lost.",
    )


def cases():
    a, totals = process()
    assert totals == read("checks/cross-arm.json")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(a[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(a)
    assert stream.getvalue() == (BASE / "checks/cross-arm.csv").read_text()
    chosen = {}
    for r in read("qualification/samples.json"):
        n = len(r["history"])
        row = r["identity"]
        assert n == int(row["first_different_position_0"]) > 0
        for arm, run in r["running"].items():
            assert len(run) == 3
            for x in run:
                ids = x["ids"]
                assert ids[:n] == r["history"] and ids[n] == r["next_token"][arm]
                assert (
                    sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                    == row["ref_sha" if arm == row["baseline"] else "test_sha"]
                )
        chosen[r["key"]] = dict(first_output_index=n, token=r["next_token"])
    assert len(chosen) == 3
    return dict(
        stable_contrasts=totals,
        examples=chosen,
        fixed_prefix_logits="BLOCKED on the 3 disputed samples",
        reason="No historical full logits or physical batch trace for these W requests. No H100 rerun on this head.",
    )


def build():
    return dict(
        code=HEAD,
        base=UPSTREAM,
        h100_timed_source=H100,
        overall="LOCAL CHECKS PASSED WITH OPEN DEVICE AND ATTRIBUTION CHECKS",
        cpu=checks(),
        performance=metrics(),
        historical_h100=h100(),
        w5=w5(),
        cancel_dram=dram(),
        outputs=cases(),
        verification="The evidence audit checks consistency. It does not turn incomplete windows or unobserved GPU overlaps into passes.",
    )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE")
    summary = build()
    if sys.argv[1:] == ["--emit"]:
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    elif len(sys.argv) == 1:
        assert summary == read("correctness.json"), (
            "Report differs from stored evidence"
        )
        print(
            "PASS: CPU results, 280 windows, 16190 request records, 1536 owners, 72 traces, W5 controls, DRAM cancellation and 83 stable contrasts"
        )
    else:
        sys.exit("Expected no arguments or --emit")
