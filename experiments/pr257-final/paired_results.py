"""Evaluate completed, independent RTX service arms. Keep every attempt on disk."""

import argparse
import json
from pathlib import Path

from attempt_status import status
from case_summary import first, forced, prefix, summarize, tensor_diff
from cross_forced import compare as forced_pair
from default_compare import check as default_pair
from first_difference import examine
from matched_recovery import compare
from verify_trace import cancellation, cancellation_reuse, natural, read, rows


def latest(root, case):
    matches = sorted((root / "runs" / case).glob("*/engine.log"), key=lambda f: f.stat().st_mtime)
    complete = []
    for f in matches:
        try:
            run = status(f.parent)
        except ValueError:
            continue
        if run.get("client_exit") == 0:
            complete.append(f.parent / "data")
    if not complete:
        raise ValueError(f"no completed attempt for {case}")
    return complete[-1]


def difference(a, b):
    if len(a) != len(b):
        raise ValueError("different request counts")
    return [first(x, y) for x, y in zip(a, b)]


def compact_states(left, right, label, right_label=None):
    proven = compare(left, right, label, right_label)
    return [
        dict(
            rank=r["rank"],
            equal=r["matched_equal"],
            missing=r["missing"],
            unmatched=r["unmatched"],
            different_count=len(r["different"]),
            first_keys=r["different"][:8],
        )
        for r in proven
    ]


def analyze(root, tp, kind):
    def case(k, arm, s="async", n=3072, suffix=""):
        return latest(root, f"{k}-tp{tp}-{arm}-{s}-{n}{suffix}")

    def pair(k, s="async", n=3072, suffix="", arms="BC"):
        return [case(k, a, s, n, suffix) for a in arms]

    if kind in ("natural", "sync-pressure"):
        supplement = kind == "sync-pressure"
        plan_file = "sync-frozen" if supplement else "frozen"
        frozen = {int(f.read_text()) for f in root.glob(f"reservation-tp{tp}.*/{plan_file}-blocks")}
        if len(frozen) != 1:
            raise ValueError(f"ambiguous or missing calibrated capacity: {frozen}")
        small = frozen.pop()
        configs = [
            read(f)["plan"] for f in root.glob(f"reservation-tp{tp}.*/{plan_file}-plan.json")
        ]
        workload = configs[0] if configs else dict(prompt=8, output=88, live=8)
        if any(w != workload for w in configs):
            raise ValueError("ambiguous frozen request plan")
        suffix = "-p{prompt}-o{output}-c{live}".format(**workload)
        result = {}
        for s in ("sync",) if supplement else ("sync", "async"):
            by_budget = {}
            for n in (small, 3072):
                b, c = pair("natural", s, n, suffix)
                by_budget[n] = [b, c]
                result[f"{s}-{n}"] = dict(
                    inputs=[str(b), str(c)],
                    B=natural(b),
                    C=natural(c),
                    first_token_difference=difference(
                        rows(b / "concurrent.jsonl")[-1], rows(c / "concurrent.jsonl")[-1]
                    ),
                    states=compact_states(b, c, "Recovery"),
                )
            for a, (tight, roomy) in zip("BC", zip(by_budget[small], by_budget[3072])):
                result[f"{s}-{a}-tight-v-roomy"] = difference(
                    rows(tight / "concurrent.jsonl")[-1], rows(roomy / "concurrent.jsonl")[-1]
                )
        return result
    if kind == "forced":
        a, c = pair(kind, arms="AC")
        return dict(
            inputs=[str(a), str(c)],
            free={k: forced(v)["free"] for k, v in zip("AC", (a, c))},
            matched=forced_pair(a, c),
        )
    if kind == "cancel":
        a, c = pair(kind, "sync", arms="AC")
        result = {"inputs": [str(a), str(c)]}
        for arm, data in zip("AC", (a, c)):
            f = case("cancel-free", arm)
            result[arm] = dict(free=summarize(f), free_input=str(f), matched=summarize(data))
            result[arm]["fixed_control"] = []
            for rank in range(tp):
                core = {}
                for prefix_name in ("history", "recompute-states"):
                    core[prefix_name] = tensor_diff(
                        *(
                            data / f"{prefix_name}-{label}-r{rank}.npz"
                            for label in ("fixedabort", "fixednatural")
                        )
                    )
                core["same_prefill"] = read(
                    data / f"recompute-geometry-fixedabort-r{rank}.json"
                ) == read(data / f"recompute-geometry-fixednatural-r{rank}.json")
                core["rank"] = rank
                result[arm]["fixed_control"].append(core)
        result["same_base_history"] = read(a / "cancel-reference.json") == read(
            c / "cancel-reference.json"
        )
        return result
    if kind == "async-cancel":
        res = {}
        obs = []
        for arm, data in zip("BC", pair(kind)):
            observation = cancellation(data)
            wave = rows(data / "cancel_outputs.jsonl")[-1]
            res[arm] = dict(
                input=str(data),
                observation=observation,
                reuse=cancellation_reuse(data, observation),
                drain=rows(data / "drain.jsonl")[-1],
            )
            obs.append((observation, wave))
        (p, x), (q, y) = obs

        def boundary(r):
            return [r["submit"]["op"], [x[1:] for x in r["submit"]["spans"]]]

        res["compare"] = dict(
            same_boundary=boundary(p) == boundary(q),
            survivors=difference(x["survivors"], y["survivors"]),
            replacement=first(x["replacement"], y["replacement"]),
            partial=[len(x["partial"]), len(y["partial"])],
        )
        left, right = pair(kind)
        if all((p / "reuse_fixed.jsonl").exists() for p in (left, right)):
            res["after_reuse_states"] = compact_states(left, right, "AfterReuse")
            res["after_reuse_greedy"] = difference(
                rows(left / "reuse_outputs.jsonl")[-1], rows(right / "reuse_outputs.jsonl")[-1]
            )
        return res
    if kind == "default":
        u, a = pair("width", arms="UA")
        return dict(inputs=[str(u), str(a)], **default_pair(u, a))
    if kind.startswith("prefix"):
        b, c = pair(kind)
        res = dict(inputs=[str(b), str(c)])
        for arm, data in zip("BC", (b, c)):
            res[arm] = dict(
                counter=prefix(data),
                warm_vs_reuse=compact_states(data, data, "warm", "reuse"),
                cold_vs_warm=compact_states(data, data, "cold", "warm"),
                first_observed=[examine(data, data, "cold", "warm", r) for r in range(tp)],
            )
            if kind == "prefix-physical":
                w = rows(data / "prefix-free.jsonl")
                res[arm]["greedy"] = {p["tag"]: difference(w[0]["ids"], p["ids"]) for p in w[1:]}
        for label in ("cold", "warm", "reuse"):
            res["B-C-" + label] = compact_states(b, c, label)
        return res
    if kind == "tp1":
        result = {}
        for suffix in ("", "-eager"):
            by_arm = {}
            for arm in "DUAC":
                d = case("tp1", arm, n=200, suffix=suffix)
                by_arm[arm] = d
                result[arm + suffix] = dict(
                    input=str(d),
                    enabled=read(d / "ranks.json")[0]["enabled"],
                    greedy=rows(d / "free.jsonl")[-1],
                    fixed=rows(d / "fixed.jsonl")[-1],
                )
            ref = by_arm["A"] / "padPhysical-states-r0.npz"

            def summary(left, right, subset=None):
                r = tensor_diff(left, right, subset)
                return dict(
                    count=r["count"],
                    missing=len(r["missing"]),
                    different=len(r["different"]),
                    first_differences=r["different"][:8],
                    first_missing=r["missing"][:8],
                )

            for other in "UC":
                result[f"A-{other}{suffix}"] = dict(
                    greedy=difference(
                        result["A" + suffix]["greedy"], result[other + suffix]["greedy"]
                    ),
                    fixed=difference(
                        result["A" + suffix]["fixed"], result[other + suffix]["fixed"]
                    ),
                    physical=summary(ref, by_arm[other] / ref.name),
                    logical=summary(
                        by_arm["A"] / "padExact-states-r0.npz",
                        by_arm[other] / "padExact-states-r0.npz",
                    ),
                )
            result["A-D" + suffix] = dict(
                kv_conv=summary(ref, by_arm["D"] / "native-states-r0.npz", lambda k: ":layer" in k),
                logits=summary(
                    ref, by_arm["D"] / "native-Physical-r0.npz", lambda k: k.endswith(":logits")
                ),
                greedy=difference(result["A" + suffix]["greedy"], result["D" + suffix]["greedy"]),
            )
        return result
    raise ValueError(kind)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tp", type=int, choices=(1, 2, 4))
    p.add_argument(
        "kind",
        choices=(
            "natural",
            "sync-pressure",
            "forced",
            "async-cancel",
            "cancel",
            "default",
            "prefix",
            "prefix-physical",
            "tp1",
        ),
    )
    args = p.parse_args()
    print(json.dumps(analyze(args.root, args.tp, args.kind), indent=2))
