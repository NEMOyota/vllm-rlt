"""Compare the six P1-09 short-output cohorts on a single physical card."""

import json
from collections import defaultdict
from statistics import median

from benchmarks.ascend_single_fia_report import first_diff


def summarize(out):
    def load(name):
        return json.loads((out / name).read_text())

    manifest = load("manifest.json")
    records = {
        f"{label}-{arm}": load(f"{label}-{arm}.json")
        for label, _, order in manifest["plan"]
        for arm in order
    }
    ref = records["r1-A"]
    target = ref["stages"]["target"]
    issues, differences, observations = [], [], []
    for tag, r in records.items():
        t = r["stages"]["target"]
        raw = t["raw"]
        c = r["cohort"]
        chunks = defaultdict(list)
        for batch in raw["prefill_batches"]:
            for rid, start, n in batch:
                chunks[rid].append([start, n])
        expected = [[start, 256] for start in range(3072, 4096, 256)]
        checks = dict(
            same_identity=r["identity"] == ref["identity"],
            device=r["identity"]["visible"] == manifest["physical_card"],
            sha=r["revision"] == manifest["revisions"][tag[-1]],
            cpu_affinity=t["host"]["affinity"] == manifest["affinity"],
            pool=c["num_blocks"] == t["drain"]["pool_blocks"] == 5280,
            block=c["block_size"] == 16,
            warmup=c["warmup_output_length"] == 4,
            input=c["input_sha256"] == ref["cohort"]["input_sha256"],
            hits=raw["hits"] == [3072] * 32 and raw["hit_tokens"] == 98304,
            rows=t["actual_prefill_tokens"] == 32768 and t["logical_input_tokens"] == 131072,
            chunks=t["request_chunks"] == 128
            and all(chunks.get(f"target-{i}") == expected for i in range(32)),
            schedule=raw["prefill_batches"] == target["raw"]["prefill_batches"],
            fia=raw["fia_calls"] == target["raw"]["fia_calls"] > 0
            and raw["prefill_sdpa_calls"] == target["raw"]["prefill_sdpa_calls"],
            outputs=c["output_tokens"] == 128
            and len(raw["tokens"]) == 32
            and all(len(ids) == 4 for ids in raw["tokens"]),
            drain=not t["drain"]["issues"] and raw["live_blocks_after"] == 0,
        )
        issues.extend(f"{tag}/{name}" for name, passed in checks.items() if not passed)
        issues.extend(f"{tag}/{error}" for error in raw["issues"])
        for stage, base in ref["stages"].items():
            actual = r["stages"][stage]
            left, right = (record.get("raw", record) for record in (base, actual))
            if left["hits"] != right["hits"] or len(left["tokens"]) != len(right["tokens"]):
                issues.append(f"{tag}/{stage}/cohort")
            for i, (a, b) in enumerate(zip(left["tokens"], right["tokens"])):
                difference = first_diff(a, b)
                if difference:
                    differences.append(dict(run=tag, stage=stage, request=i, **difference))
    counts = {a: records["audit-" + a]["stages"]["target"]["publication"] for a in "AB"}
    a, b = (counts[k] for k in "AB")
    theory = dict(
        expected_A=29696,
        expected_B_without_rescans=8192,
        observed_A=a["total_hashes"],
        observed_B=b["total_hashes"],
        observed_reduction_pct=100 * (1 - b["total_hashes"] / a["total_hashes"])
        if a["total_hashes"]
        else None,
        epoch_invalidations_B=b["epoch_invalidations"],
        epoch_rehashes_B=b["epoch_rehashes"],
        excess_over_B_expected=b["total_hashes"] - 8192,
    )
    if a["total_hashes"] != 29696 or b["total_hashes"] != 8192 + b["epoch_rehashes"]:
        observations.append(
            "publication hashes differ from the four-chunk model after epoch accounting"
        )
    if any(c["entries"]["publish_generated_prefix"]["hashes"] for c in counts.values()):
        issues.append("unexpected finish hashes")
    if a["lookup_hashes"] != b["lookup_hashes"]:
        observations.append("lookup hash counts differ")
    pairs = {}
    for round_id in ("r1", "r2"):
        left, right = (records[f"{round_id}-{arm}"]["stages"]["target"]["perf"] for arm in "AB")
        pairs[round_id] = {
            k: dict(
                A=v,
                B=right[k],
                B_minus_A=right[k] - v,
                change_pct=100 * (right[k] / v - 1) if v else None,
            )
            for k, v in left.items()
        }
    direction = {}
    for k, sign in (
        ("request_s", 1),
        ("ttft_p50_ms", -1),
        ("ttft_p95_ms", -1),
        ("publication_ms", -1),
        ("e2e_p95_ms", -1),
    ):
        values = [row[k]["change_pct"] for row in pairs.values()]
        direction[k] = dict(
            paired_change_pct=values,
            median_change_pct=median(values),
            improving_pairs=sum(sign * v > 0 for v in values),
        )
    status = "FAIL" if issues else "DIAGNOSTIC" if differences or observations else "PASS"
    return dict(
        status=status,
        structural_issues=issues,
        output_differences=differences,
        mechanism_deviations=observations,
        formal_pairs=2 if status == "PASS" else 0,
        hash_theory=theory,
        hash_counts=counts,
        pairs=pairs,
        directions=direction,
        publication_time={
            k: v["stages"]["target"]["publication"]
            for k, v in records.items()
            if v["mode"] == "time"
        },
        host={k: v["stages"]["target"]["host"] for k, v in records.items() if v["mode"] == "time"},
    )
