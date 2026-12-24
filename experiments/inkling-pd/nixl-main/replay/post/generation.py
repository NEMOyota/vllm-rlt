"""Free-run comparison by workload, request index and round. No text is exported."""

from __future__ import annotations
import argparse
import json
import sys
import statistics
from pathlib import Path
from collections import defaultdict
from reduce import lines, table, dump, PRIMARY, ABLATE


def same_length_error(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def pair_results(root, dest, kit):
    sys.path.insert(0, str(kit / "scripts"))
    from plan import get_plans, ARMS, digest

    identity = get_plans()
    dest.mkdir(exist_ok=True, parents=True)
    outputs = {}
    hashes = {}
    failure = []
    inventory = defaultdict(set)
    for arm in ARMS:
        f = root / arm / "formal.jsonl"
        if not f.exists():
            continue
        for w in lines(f):
            assert w["arm"] == arm
            case, j = w["key"].rsplit("-", 1)
            j = int(j) + 1
            params = identity[w["key"]]["requests"]
            for i, (x, r) in enumerate(zip(params, w["requests"], strict=True)):
                assert i == r["j"] == x["index"]
                k = (arm, case, j, i)
                assert k not in outputs, k
                req = digest(x)
                hashes[case, j, i] = req
                inventory[arm].add(case)
                if r["status"] == "PASS":
                    assert r["ids"] and isinstance(r["ids"], list)
                    outputs[k] = tuple(r["ids"])
                else:
                    failure.append(
                        dict(
                            arm=arm,
                            case=case,
                            rep=j,
                            index=i,
                            received=len(r["ids"]),
                            error=r.get("error"),
                            details=r.get("reason"),
                        )
                    )
                    outputs[k] = None
    summaries = []
    detail = []
    stable = []
    repeat = []
    for b, a in PRIMARY + ABLATE:
        for case in sorted(inventory[b] & inventory[a]):
            stats = []
            by_prompt = defaultdict(list)
            for j in (1, 2, 3):
                for i, x in enumerate(identity[f"{case}-{j - 1}"]["requests"]):
                    p = outputs.get((b, case, j, i))
                    q = outputs.get((a, case, j, i))
                    if p is None or q is None:
                        continue
                    first = same_length_error(p, q)
                    row = dict(
                        baseline=b,
                        arm=a,
                        case=case,
                        round=j,
                        idx=i,
                        prompt_sha256=hashes[case, j, i],
                        ref_len=len(p),
                        arm_len=len(q),
                        first_different_position_0=first,
                        first_token_changed=first == 0,
                        length_changed=len(p) != len(q),
                        equal=p == q,
                    )
                    stats.append(row)
                    if first is not None:
                        detail.append(row)
                    by_prompt[i, hashes[case, j, i]].append((p, q, first))
            both = len(stats)
            if not both:
                continue
            locked = [
                (i, k, s)
                for (i, k), s in by_prompt.items()
                if len(s) == 3 and len(set((p, q) for p, q, f in s)) == 1
            ]
            for i, h, v in locked:
                first = v[0][2]
                if first is not None:
                    x, y, _ = v[0]
                    stable.append(
                        dict(
                            baseline=b,
                            arm=a,
                            case=case,
                            idx=i,
                            prompt_sha256=h,
                            first_different_position_0=first,
                            ref_len=len(x),
                            arm_len=len(y),
                            ref_sha=digest(x),
                            test_sha=digest(y),
                        )
                    )
            disagreements = [
                r["first_different_position_0"] for r in stats if not r["equal"]
            ]
            summaries.append(
                dict(
                    baseline=b,
                    arm=a,
                    case=case,
                    paired_requests=both,
                    different=len(disagreements),
                    first_token_changes=sum(r["first_token_changed"] for r in stats),
                    different_lengths=sum(r["length_changed"] for r in stats),
                    median_divergence_0=statistics.median(disagreements)
                    if disagreements
                    else None,
                    stable_both_positions=len(locked),
                    stable_divergences=sum(z[2][0][2] is not None for z in locked),
                    plan_positions=len(by_prompt),
                )
            )
    for a in ARMS:
        for case in sorted(inventory[a]):
            pairs = changed = first_diff = stable_n = variable = 0
            n = len(identity[f"{case}-0"]["requests"])
            for i in range(n):
                if (
                    any((case, j, i) not in hashes for j in [1, 2, 3])
                    or len({hashes[case, j, i] for j in [1, 2, 3]}) != 1
                ):
                    continue
                v = [outputs.get((a, case, j, i)) for j in [1, 2, 3]]
                if not all(v):
                    continue
                stable_n += 1
                variable += len(set(v)) > 1
                for p, q in [(v[0], v[1]), (v[0], v[2]), (v[1], v[2])]:
                    pairs += 1
                    changed += p != q
                    first_diff += p[0] != q[0]
            if stable_n:
                repeat.append(
                    dict(
                        arm=a,
                        case=case,
                        repeated_positions=stable_n,
                        variable_positions=variable,
                        round_pairs=pairs,
                        different=changed,
                        first_token_changes=first_diff,
                    )
                )
    total = {}
    for b, a in PRIMARY:
        vals = [
            r
            for r in summaries
            if r["case"].startswith("W") and r["arm"] == a and r["baseline"] == b
        ]
        if not vals:
            continue
        total[a + "/" + b] = {
            k: sum(x[k] for x in vals)
            for k in (
                "paired_requests",
                "different",
                "first_token_changes",
                "different_lengths",
                "stable_both_positions",
                "stable_divergences",
                "plan_positions",
            )
        }
    for a in ARMS:
        subset = [r for r in repeat if r["case"].startswith("W") and r["arm"] == a]
        if subset:
            total["within-" + a] = {
                k: sum(x[k] for x in subset)
                for k in (
                    "repeated_positions",
                    "variable_positions",
                    "round_pairs",
                    "different",
                    "first_token_changes",
                )
            }
    table(dest / "output-differences.csv", summaries)
    table(dest / "repeat-differences.csv", repeat)
    table(dest / "first-token-positions.csv", detail)
    table(dest / "stable-differences.csv", stable)
    if failure:
        table(dest / "failures.csv", failure)
    dump(dest / "generation.json", total)
    print(json.dumps(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("runs", "dest", "kit"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    pair_results(a.runs, a.dest, a.kit)
