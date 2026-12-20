"""Optional four-run comparison for real requests at two physical widths."""

from __future__ import annotations

import json
from pathlib import Path


def plan(args, pins):
    jobs = []
    for family, model in [("var", args.model), ("fixed", args.fixed_model)]:
        if not model:
            continue
        group = family[0] + str(args.tp)
        for origin, phase, label, control in [
            ("base", "q12", "base", False),
            ("base", "q25", "basecontrol", True),
            ("candidate", "q23", "control", True),
            ("candidate", "q24", "sync", False),
        ]:
            jobs.append(
                dict(
                    id=f"{phase}-{group}-{label}",
                    family=family,
                    model=model,
                    devices=args.devices,
                    revision=pins[origin],
                    expect_padding=origin == "candidate",
                    profile="paritycontrol" if control else "parity",
                    deep_pairs=phase != "q12",
                )
            )
    return jobs


def evaluate(group, matched, paths):
    counts = matched["comparisons"]
    conditions = paths["conditions"]
    expected = (63, 482) if group.startswith("v") else (50, 385)
    errors = []
    if matched["group"] != group or paths["group"] != group:
        errors.append("mixed models or topologies")
    if matched["matched_status"] != "PASS" or not matched["same_physical_pages"]:
        errors.append("same-width comparison")
    if paths["attribution_control"] != "PASS" or paths["errors"]:
        errors.append("four-way comparison")
    if (
        not counts["states"]
        or not counts["full_logits"]
        or not conditions.get("cross_width_events")
    ):
        errors.append("insufficient comparison coverage")
    pair = paths["pairs"]["normal_base_vs_candidate"]
    if (pair["requests"], pair["tokens"]) != expected or (
        conditions["requests"],
        conditions["slots"],
    ) != expected:
        errors.append("unexpected request or token counts")
    if (
        pair["changed_requests"] != len(matched["free_generation"])
        or counts.get("changes_with_width_event", 0) != pair["changed_requests"]
    ):
        errors.append("unexplained output change")
    return dict(
        group=group,
        comparison_checks="FAIL" if errors else "PASS",
        errors=errors,
        cross_width_generation="DIFFERENT" if pair["changed_requests"] else "EQUAL",
        requests=pair["requests"],
        changed_requests=pair["changed_requests"],
        tokens=pair["tokens"],
        different_tokens=pair["id_mismatches"],
        measured_state_digests=counts["states"],
        measured_logit_rows=counts["full_logits"],
    )


def report(runs: Path, group: str, dest: Path):
    from four_way import audit
    from paired_controls import collect

    matched = collect(runs, group, graph="q24")
    paths = audit(runs, group)
    result = evaluate(group, matched, paths)
    (dest / f"attribution-{group}.json").write_text(
        json.dumps(dict(summary=result, matched=matched, paths=paths), indent=1)
    )
    print(json.dumps(result), flush=True)
    if result["errors"]:
        raise AssertionError(f"See attribution-{group}.json before drawing any conclusions")
    return result
