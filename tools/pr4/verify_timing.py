"""Cross-check scored latencies against the public per-request table."""

from __future__ import annotations

from collections import defaultdict
import argparse
import math
from pathlib import Path
from statistics import quantiles, median

from aggregate import ROOT, W, load, emit


def cut(values, q):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[q - 1]


def check(folder: Path):
    def key(r):
        return tuple(r[k] for k in ("phase", "arm", "workload", "rep"))

    indexed = defaultdict(list)
    for row in load(folder / "request-timings.csv"):
        indexed[key(row)].append(row)
    assert len(indexed) == 330
    primary = defaultdict(list)
    validated = []
    for r in load(folder / "windows.csv"):
        phase, arm, test, rep = key(r)
        reqs = indexed.pop(key(r))
        assert set(int(q["request"]) for q in reqs) == set(range(int(r["requests"])))
        served = [q for q in reqs if q["ok"] == "True"]
        assert len(served) == int(r["requests"]) - int(r["failed"])
        assert sum(int(q["output_tokens"]) for q in served) == int(r["output_tokens"])
        duration = float(r["wall_s"])
        assert math.isclose(
            int(r["output_tokens"]) / duration, float(r["output_tps"]), rel_tol=1e-6
        )
        assert math.isclose(
            len(served) / duration, float(r["completed_rps"]), rel_tol=1e-6
        )
        rebuilt = 0
        max_error = 0.0
        for name, p in (("ttft", "ttft_ms"), ("tpot", "tpot_ms"), ("e2e", "e2e_ms")):
            seq = [float(q[p]) for q in served if q[p] != ""]
            for pct in (50, 95, 99):
                k = f"{name}_p{pct}_ms"
                observed = cut(seq, pct)
                if observed is None:
                    assert r[k] == ""
                    continue
                err = abs(observed - float(r[k]))
                assert err < 0.00002, (key(r), k, observed, r[k])
                max_error = max(max_error, err)
                rebuilt += 1
                if test in W:
                    primary[test, arm, k].append(observed)
        if test in W:
            primary[test, arm, "output_tps"].append(int(r["output_tokens"]) / duration)
            assert sum(q["itl_matches"] == "False" for q in served) == int(
                r["itl_count_mismatch"]
            )
        else:
            assert sum(q["merged"] == "True" for q in served) == int(
                r["merged_requests"]
            )
            for cohort in ["short", "long"]:
                sample = [
                    q
                    for q in served
                    if (int(q["input_tokens"]) <= 256) == (cohort == "short")
                ]
                continuous = [
                    q
                    for q in sample
                    if q["merged"] == "False" and int(q["output_tokens"]) >= 8
                ]
                assert len(continuous) == int(r[cohort + "_eligible"])
                for col, k in [("first_gap_ms", "firstgap"), ("time_to_8_ms", "t8")]:
                    for p in (50, 95, 99):
                        wanted = r[cohort + "_" + k + str(p)]
                        timing = cut([float(x[col]) for x in continuous], p)
                        if timing is None:
                            assert wanted == ""
                        else:
                            err = abs(timing - float(wanted))
                            assert err < 0.00002, (key(r), k, timing, wanted)
                            max_error = max(max_error, err)
                            rebuilt += 1
        total = sum(int(q["itl_count"]) for q in served)
        expected = sum(max(0, int(q["output_tokens"]) - 1) for q in served)
        assert total == int(r["itl_intervals"])
        validated.append(
            dict(
                phase=phase,
                arm=arm,
                workload=test,
                rep=rep,
                requests=len(reqs),
                recomputed_percentiles=rebuilt,
                max_abs_ms=round(max_error, 8),
                expected_itl_if_each_token_delivered_singly=expected,
                reported_itl=total,
                requests_with_expected_number_of_intervals=sum(
                    q["itl_matches"] == "True" for q in served
                ),
                actual_last_completion_ms=max(
                    float(q["offset_ms"]) + float(q["e2e_ms"]) for q in served
                ),
                wall_ms=duration * 1000,
            )
        )
    assert not indexed
    tests = load(folder / "rfc236.csv")
    assert len(tests) == 140
    for g in tests:
        test, metric = g["workload"], g["metric"]
        a, b = (median(primary[test, arm, metric]) for arm in ["A", g["arm"]])
        score = b / a if metric == "output_tps" else a / b
        assert abs(score - float(g["attainment"])) < 0.00002
        if g["verdict"] != "BLOCKED":
            assert (score >= 0.95) == (g["verdict"] == "PASS"), g
    emit(folder / "timing-crosscheck.csv", validated)
    print(
        "Verified",
        len(validated),
        "windows,",
        sum(x["recomputed_percentiles"] for x in validated),
        "quantiles,",
        len(tests),
        "primary ratios. Max timing difference from export rounding",
        max(r["max_abs_ms"] for r in validated),
        "ms.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=ROOT)
    if not __debug__:
        raise RuntimeError("Assertions required")
    check(cli.parse_args().folder)
