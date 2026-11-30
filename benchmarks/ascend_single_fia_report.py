"""Whole-output checks and within-round TTFT contrasts for a single-card W1/W3 run."""

import json
from collections import defaultdict
from statistics import median

# Reference first. OFF -> MISS measures the cache management cost on a cold target.
COMPARISONS = (
    ("A_OFF", "A_HIT"),
    ("A_MISS", "A_HIT"),
    ("B_OFF", "B_HIT"),
    ("B_MISS", "B_HIT"),
    ("A_HIT", "B_HIT"),
    ("A_MISS", "B_MISS"),
    ("A_OFF", "B_OFF"),
    ("B_OFF", "B_MISS"),
)
LEGACY_MISS = ("A_OFF", "A_MISS")


def first_diff(a, b):
    for pos, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return dict(position=pos, a=x, b=y)
    if len(a) != len(b):
        return dict(position=min(len(a), len(b)) + 1, lengths=[len(a), len(b)])
    return None


def compare(a, b):
    diff = first_diff(a["tokens"][0], b["tokens"][0])
    issues = []
    for r in (a, b):
        issues.extend(f"{r['arm']}_{r['state']} {issue}" for issue in r["issues"])
        if r["repeat_difference"]:
            issues.append(f"{r['arm']}_{r['state']} output differs from its first round")
    if a["target_sha256"] != b["target_sha256"]:
        issues.append("target changed")
    if (a["state"] == "MISS") == (b["state"] == "MISS") and a["donor_sha256"] != b["donor_sha256"]:
        issues.append("donor changed")
    if "config" in a or "config" in b:

        def comparable_config(row):
            cfg = row.get("config", {})
            cache = dict(cfg.get("cache", {}))
            cache.pop("enable_prefix_caching", None)
            return dict(cfg, cache=cache)

        if comparable_config(a) != comparable_config(b):
            issues.append("effective configuration differs")
    if a["decode_sdpa_calls"] != b["decode_sdpa_calls"]:
        issues.append("decode call counts differ")
    ref, test = a["ttft_p50_ms"], b["ttft_p50_ms"]
    return dict(
        case=a["case"],
        round=a["round"],
        reference=f"{a['arm']}_{a['state']}",
        candidate=f"{b['arm']}_{b['state']}",
        pair_status="DIAGNOSTIC" if issues or diff else "PASS",
        checks=issues,
        first_diff=diff,
        identical_output=diff is None,
        reference_ms=ref,
        candidate_ms=test,
        delta_ms=test - ref,
        saved_ms=ref - test,
        change_pct=100 * (test - ref) / ref,
        reduction_pct=100 * (ref - test) / ref,
    )


def diagnosis(pairs):
    hit = pairs["A_HIT", "B_HIT"]
    controls = [pairs[key] for key in (("A_OFF", "B_OFF"), ("A_MISS", "B_MISS")) if key in pairs]
    if hit["checks"] or any(row["pair_status"] != "PASS" for row in controls):
        label = "CONFOUNDED"
    elif not hit["identical_output"]:
        label = (
            "CANDIDATE_HIT_DIFFERENCE" if len(controls) == 2 else "HIT_DIFFERENCE_WITHOUT_CONTROLS"
        )
    else:
        label = "HIT_AB_MATCH"
    effect = "NO_SAME_ROUND_OFF"
    if controls:
        if label == "CONFOUNDED" or any(p["checks"] for p in pairs.values()):
            effect = "CONFOUNDED"
        else:
            legacy_ok = pairs["A_OFF", "A_HIT"]["identical_output"]
            new_ok = pairs["B_OFF", "B_HIT"]["identical_output"]
            if legacy_ok and not new_ok:
                effect = "NEW_HIT_VS_OFF_DIFFERENCE"
            elif not legacy_ok and new_ok:
                effect = "LEGACY_DIFFERENCE_RESOLVED"
            elif not legacy_ok:
                effect = (
                    "SAME_LEGACY_DIFFERENCE"
                    if hit["identical_output"]
                    else "CHANGED_LEGACY_DIFFERENCE"
                )
            else:
                effect = "HIT_MATCHES_OFF"
    return dict(
        case=hit["case"],
        round=hit["round"],
        hit_comparison=label,
        cache_effect=effect,
        hit_first_diff=hit["first_diff"],
        paired_cold_controls=len(controls),
        # null when this round had no same-round OFF observations
        legacy_cache_differences={
            state: pairs["A_OFF", state]["first_diff"]
            for state in ("A_MISS", "A_HIT")
            if ("A_OFF", state) in pairs
        }
        if controls
        else None,
    )


def distributions(rows):
    stats = dict(rounds=len(rows), improved_rounds=sum(r["saved_ms"] > 0 for r in rows))
    for key in (
        "reference_ms",
        "candidate_ms",
        "delta_ms",
        "change_pct",
        "saved_ms",
        "reduction_pct",
    ):
        values = [r[key] for r in rows]
        for prefix, func in (("median", median), ("min", min), ("max", max)):
            stats[f"{prefix}_{key}"] = func(values) if values else None
    return stats


def summarize(runs, expected_keys):
    grouped = defaultdict(dict)
    for r in runs:
        group = grouped[r["case"], r["round"]]
        key = f"{r['arm']}_{r['state']}"
        if key in group:
            raise ValueError(f"duplicate {r['case']} round {r['round']} {key}")
        group[key] = r
    observed = {(case, i, key) for (case, i), arms in grouped.items() for key in arms}
    if observed != expected_keys:
        raise ValueError(f"incomplete or unexpected run matrix: {sorted(observed ^ expected_keys)}")

    comparisons, diagnoses = [], []
    by_contrast = defaultdict(list)
    for (case, _), arms in sorted(grouped.items()):
        pairs = {
            (a, b): compare(arms[a], arms[b])
            for a, b in (*COMPARISONS, LEGACY_MISS)
            if a in arms and b in arms
        }
        diag = diagnosis(pairs)
        status = "PASS" if all(p["pair_status"] == "PASS" for p in pairs.values()) else "DIAGNOSTIC"
        diagnoses.append(dict(**diag, round_status=status))
        for (a, b), row in pairs.items():
            row.update(round_status=status, execution_order=",".join(arms))
            comparisons.append(row)
            by_contrast[case, a, b].append(row)

    summaries, rates = [], []
    for (case, a, b), rows in by_contrast.items():
        common = dict(case=case, reference=a, candidate=b)
        ok = sum(r["identical_output"] for r in rows)
        rates.append(
            dict(
                **common,
                matches=ok,
                total=len(rows),
                rate=ok / len(rows),
                structural_or_repeat_issues=sum(bool(r["checks"]) for r in rows),
                first_differences=[
                    dict(round=r["round"], **r["first_diff"]) for r in rows if r["first_diff"]
                ],
            )
        )
        if (a, b) == LEGACY_MISS:
            continue
        for cohort in ("ALL", "PASS", "DIAGNOSTIC"):
            selected = [r for r in rows if cohort == "ALL" or r["round_status"] == cohort]
            summaries.append(dict(**common, cohort=cohort, **distributions(selected)))
    ab = [r for r in comparisons if r["reference"][2:] == r["candidate"][2:]]
    on_off = [
        r
        for r in comparisons
        if r["reference"].endswith("_OFF") and r["reference"][0] == r["candidate"][0]
    ]
    agreement_totals = []
    for case in sorted({r["case"] for r in comparisons}):
        for family, rows in (("A/B full generation", ab), ("cache ON/OFF", on_off)):
            selected = [r for r in rows if r["case"] == case]
            matches = sum(r["identical_output"] for r in selected)
            agreement_totals.append(
                dict(
                    case=case,
                    family=family,
                    matches=matches,
                    total=len(selected),
                    rate=matches / len(selected),
                )
            )
    return dict(
        agreement_totals=agreement_totals,
        status="PASS" if all(d["round_status"] == "PASS" for d in diagnoses) else "DIAGNOSTIC",
        ab_status="PASS" if all(r["pair_status"] == "PASS" for r in ab) else "DIAGNOSTIC",
        cache_output_status="PASS" if all(r["identical_output"] for r in on_off) else "DIFFERENCE",
        output_agreement=rates,
        diagnoses=diagnoses,
        summary=summaries,
    ), comparisons


def csv_pairs(rows):
    return [
        dict(row, checks=json.dumps(row["checks"]), first_diff=json.dumps(row["first_diff"]))
        for row in rows
    ]
