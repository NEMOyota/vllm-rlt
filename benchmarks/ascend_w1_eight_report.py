"""Recompute the independent-card W1 screening report from one server's directory."""

import argparse
import csv
import json
import math
from pathlib import Path

from benchmarks.ascend_single_fia_report import first_diff

GROUPS = ("A_OFF", "B_OFF", "A_MISS", "B_MISS", "A_HIT", "B_HIT", "B_OFF", "B_MISS")
METRICS = ("ttft_p50_ms", "tpot_p50_ms", "output_tok_s", "wall_s")
NEAR_DOUBLE = 1.8
PAIRS = (
    ("single_hit_fia", 4, 5),
    ("dispatch_off", 0, 1),
    ("dispatch_miss", 2, 3),
    ("cache_miss_cost", 1, 3),
    ("cache_miss_cost_replica", 6, 7),
    ("cache_hit_benefit", 1, 5),
    ("cache_hit_benefit_replica_off", 6, 5),
    ("repeat_B_OFF", 1, 6),
    ("repeat_B_MISS", 3, 7),
)


def save(file, data):
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(file)


def csv_rows(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def spread(name, metric, samples):
    lo, hi = min(samples, key=samples.get), max(samples, key=samples.get)
    ratio = samples[hi] / samples[lo]
    return dict(
        name=name,
        metric=metric,
        min_card=lo,
        max_card=hi,
        minimum=samples[lo],
        maximum=samples[hi],
        max_over_min=ratio,
        near_twofold=ratio >= NEAR_DOUBLE,
    )


def summarize(root):
    manifest = json.loads((root / "manifest.json").read_text())
    codes_file = root / "exit_codes.json"
    codes = json.loads(codes_file.read_text()) if codes_file.exists() else {}
    issues, missing, records, stages, cards = [], [], {}, {}, []
    for card, group in enumerate(GROUPS):
        folder = root / f"card-{card}"
        try:
            result = json.loads((folder / "result.json").read_text())
            phases = json.loads((folder / "stages.json").read_text())
            row, identity = result["target"], result["identity"]
            warm, target = phases["warm"], phases["target"]
            if (
                identity["run_id"],
                identity["machine"],
                identity["host"],
                identity["card"],
                identity["group"],
                identity["logical_device"],
            ) != (manifest["run_id"], manifest["machine"], manifest["host"], card, group, 0):
                raise ValueError("worker identity differs from assignment")
            if any(identity[k] != v for k, v in manifest["devices"][card].items()):
                raise ValueError("worker device mapping differs from manifest")
            if (
                not all(math.isfinite(row[k]) and row[k] > 0 for k in METRICS)
                or not math.isfinite(warm["tpot_p50_ms"])
                or warm["tpot_p50_ms"] <= 0
            ):
                raise ValueError("missing or invalid timing")
            if any(row[k] != target[k] for k in METRICS):
                raise ValueError("target timing disagrees with per-stage evidence")
            hits = 96 if group.endswith("_HIT") else 0
            fia = 96 if group == "B_HIT" else 0
            completion = row["completions"]["target-0"]
            if (
                row["arm"] + "_" + row["state"] != group
                or row["issues"]
                or identity["hf32"]
                or row["config"]["seed"] != manifest["seed"]
                or row["config"]["cache"]["enable_prefix_caching"] != (group[2:] != "OFF")
                or row["pool_blocks"] != 128
                or row["hits"] != [hits]
                or row["hit_tokens"] != hits
                or row["prefill_rows"] != 128 - hits
                or row["prefill_sdpa_calls"] != 96 - fia
                or row["fia_calls"] != fia
                or not math.isclose(row["output_tok_s"] * row["wall_s"], 128, rel_tol=1e-8)
                or row["decode_sdpa_calls"] != 12192
                or row["live_blocks_after"] != 0
                or completion
                != dict(output_length=128, exit_depths=[4] * 128, finish_reason="length")
                or len(row["tokens"]) != 1
                or len(row["tokens"][0]) != 128
                or phases["primer"]["hit_tokens"] != 0
                or any(
                    phases[k]["issues"] or phases[k]["live_blocks_after"]
                    for k in ("warm-donor", "warm", "primer", "target")
                )
            ):
                issues.append(
                    f"card {card}: W1 route, completion or release check failed; see raw result"
                )
            leaf = next(iter(identity.get("cpu_cgroups", {})), None)
            throttling = target.get("cgroup_delta", {}).get(leaf, {})
            cards.append(
                dict(
                    card=card,
                    group=group,
                    pid=identity["pid"],
                    runtime_id=identity["runtime_id"],
                    smi_board=identity["smi_board"],
                    smi_chip=identity["smi_chip"],
                    cpu_affinity=identity["cpu_affinity"],
                    cpu_cgroup=leaf,
                    target_nr_throttled=throttling.get("nr_throttled"),
                    target_throttled_us=throttling.get("throttled_usec"),
                    target_process_cpu_s=target.get("process_cpu_s"),
                    **{k: row[k] for k in METRICS},
                    warm_donor_s=phases["warm-donor"]["wall_s"],
                    warm_s=warm["wall_s"],
                    primer_s=phases["primer"]["wall_s"],
                    warm_tpot_ms=warm["tpot_p50_ms"],
                    target_over_warm_tpot=row["tpot_p50_ms"] / warm["tpot_p50_ms"],
                    hit_tokens=row["hit_tokens"],
                    **{
                        k: row[k]
                        for k in (
                            "prefill_rows",
                            "prefill_sdpa_calls",
                            "fia_calls",
                            "decode_sdpa_calls",
                            "live_blocks_after",
                        )
                    },
                )
            )
            records[card] = row
            stages[card] = phases
        except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
            missing.append(card)
            issues.append(f"card {card}: {exc}")
    exits_complete = isinstance(codes, list) and len(codes) == 8
    if not exits_complete:
        issues.append("missing eight launcher exit codes")
    elif any(codes):
        issues.append(f"worker exit codes: {codes}")
    if len({c["pid"] for c in cards}) != len(cards):
        issues.append("duplicate worker PID")
    output_differences = []
    if records:
        base = min(records)
        for card, row in records.items():
            if row["target_sha256"] != records[base]["target_sha256"]:
                issues.append(f"card {card}: different target inputs")
            d = first_diff(records[base]["tokens"][0], row["tokens"][0])
            if d:
                output_differences.append(dict(reference_card=base, card=card, **d))
        for is_miss in (True, False):
            donors = {
                r["donor_sha256"]
                for i, r in records.items()
                if GROUPS[i].endswith("_MISS") == is_miss
            }
            if len(donors) > 1:
                issues.append("donor mismatch within matching primer conditions")
    comparisons = []
    for label, a, b in PAIRS:
        if not {a, b} <= records.keys():
            continue
        diff = first_diff(records[a]["tokens"][0], records[b]["tokens"][0])
        for metric in METRICS:
            ref, test = records[a][metric], records[b][metric]
            change = 100 * (test / ref - 1)
            comparisons.append(
                dict(
                    comparison=label,
                    reference_card=a,
                    reference=GROUPS[a],
                    candidate_card=b,
                    candidate=GROUPS[b],
                    metric=metric,
                    matched_target=records[a]["target_sha256"] == records[b]["target_sha256"],
                    identical_output=diff is None,
                    first_diff=json.dumps(diff),
                    reference_value=ref,
                    candidate_value=test,
                    delta=test - ref,
                    change_pct=change,
                    improvement_pct=change if metric == "output_tok_s" else -change,
                )
            )
    screens = []
    for label, ids, metrics in (
        ("all_target", range(8), ("wall_s", "tpot_p50_ms", "output_tok_s")),
        ("cold_target", (0, 1, 2, 3, 6, 7), ("ttft_p50_ms",)),
        ("repeat_B_OFF", (1, 6), METRICS),
        ("repeat_B_MISS", (3, 7), METRICS),
    ):
        if set(ids) <= records.keys():
            for metric in metrics:
                screens.append(spread(label, metric, {i: records[i][metric] for i in ids}))
    stage_flags = [
        c["card"]
        for c in cards
        if max(c["target_over_warm_tpot"], 1 / c["target_over_warm_tpot"]) >= NEAR_DOUBLE
    ]
    overlap = None
    if len(stages) == 8:
        overlap = (
            max(
                0,
                min(v["target"]["end_ns"] for v in stages.values())
                - max(v["target"]["start_ns"] for v in stages.values()),
            )
            / 1e9
        )
    status = (
        "INCOMPLETE"
        if missing or not exits_complete
        else "DIAGNOSTIC"
        if issues or output_differences
        else "PASS"
    )
    screen = (
        "REVIEW_SPREAD"
        if stage_flags or any(s["near_twofold"] for s in screens)
        else "NO_NEAR_2X_OBSERVED"
    )
    result = dict(
        machine=manifest["machine"],
        run_id=manifest["run_id"],
        git=manifest["git"],
        status=status,
        speed_screen=screen if status == "PASS" else "DIAGNOSTIC_ONLY",
        threshold_ratio=NEAR_DOUBLE,
        shared_target_window_s=overlap,
        overlapping_cpu_masks=[
            [left["card"], right["card"]]
            for i, left in enumerate(cards)
            for right in cards[i + 1 :]
            if set(left["cpu_affinity"]).intersection(right["cpu_affinity"])
        ],
        unverified_board_ids=[c["card"] for c in cards if c["smi_board"] is None],
        missing_cards=missing,
        issues=issues,
        full_output_agreement=len(records) == 8 and not output_differences,
        first_token_differences=output_differences,
        spreads=screens,
        warm_to_target_tpot_flagged_cards=stage_flags,
    )
    save(root / "summary.json", result)
    csv_rows(root / "cards.csv", cards, list(cards[0]) if cards else ["card", "group"])
    csv_rows(
        root / "comparisons.csv",
        comparisons,
        list(comparisons[0]) if comparisons else ["comparison", "metric"],
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="existing per-server run directory")
    result = summarize(parser.parse_args().out)
    print(result["status"], result["speed_screen"])
    raise SystemExit(int(result["status"] != "PASS"))
