"""Inspect Phase2/P1-07 historical evidence, run the two B3 controls, and report attribution."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks import ascend_generated_kv as turn
from benchmarks.ascend_phase2.hit_controls import run_lane
from benchmarks.ascend_phase2.w4_off import FINAL, IDENTITY, ROOT, read
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.ascend_single_fia_report import first_diff
from benchmarks.c4_op_replay import load_tensor
from benchmarks.incremental_prefix_hash import git, save
from benchmarks.w4_fia_replay import metric

CASES = {
    "short": ("turn-770929007", 770929007, "5", 2, [98, 4316, 98]),
    "long": ("turn-long", 797543261, "6", 33, [198, 24, 24]),
}
LABELS = ("A1", "B0", "C0", "B1", "C1")
PAIRS = ("AB", "AC", "BC")


def same_input(x, y):
    return (
        all(x[k] == y[k] for k in ("prompt", "suffix", "second_input_sha256"))
        and x["first"]["tokens"] == y["first"]["tokens"]
    )


def pairs(rows):
    return {
        a + b: first_diff(rows[a]["second"]["tokens"][0], rows[b]["second"]["tokens"][0])
        for a, b in PAIRS
    }


def p107_record(source, case, seed, rows, weights):
    if source is None:
        return dict(available=False, reason="P1-07 raw directory not supplied")
    m = read(source / "manifest.json")
    paths = list(source.glob(f"{case}-r1-s{seed}-card*"))
    if len(paths) != 1 or m["weights"] != weights or m["mode"] != "diagnose":
        raise ValueError(f"{case}: mismatched P1-07 run")
    (path,) = paths
    old = {a: read(path / (a + ".json")) for a in "ABC"}
    if any(
        r["seed"] != seed
        or r["arm"] != a
        or "910B3" not in r["chip"].upper()
        or r["issues"]
        or not same_input(r, rows[a])
        for a, r in old.items()
    ):
        raise ValueError(f"{case}: P1-07 identity or inputs differ")
    return dict(
        available=True,
        source=str(path),
        commit=m["commit"],
        pairs=pairs(old),
        arms={a: historical_facts(r) for a, r in old.items()},
        numeric={
            k: read(path / f"{k[0]}-{k[1]}-numeric.json")
            for k in PAIRS
            if (path / f"{k[0]}-{k[1]}-numeric.json").exists()
        },
    )


def historical_facts(r):
    return dict(
        checks=r["checks"],
        frontiers=r["first_written_frontiers"],
        shared_groups=r["second_borrowed_groups"],
        first_drain=r["first_drain"],
        second_drain=r["second_drain"],
        first_history=r["first"]["tokens"][0],
        second_input_sha=r["second_input_sha256"],
        routes={
            s: {
                k: r[s][k]
                for k in (
                    "hits",
                    "prefill_rows",
                    "chunks",
                    "fia_calls",
                    "prefill_sdpa_calls",
                    "decode_sdpa_calls",
                )
            }
            for s in ("first", "second")
        },
    )


def inventory(source, p107):
    m = read(source / "manifest.json")
    if m["revisions"]["candidate"] != FINAL:
        raise ValueError("wrong Phase2 runtime")
    refs = {}
    stage1 = {}
    for name, (file, seed, card, pos, signature) in CASES.items():
        raw = read(source / (file + ".json"))
        data, j, identity = raw["data"], raw["job"], raw["identity"]
        rows = data["rows"]
        if (
            raw["status"] != "DIAGNOSTIC"
            or data["errors"]
            or j["kind"] != "dialogue"
            or j["seed"] != seed
            or bool(j.get("long")) != (name == "long")
            or j["card"] != card
            or identity["card"] != card
            or identity["sha"] != FINAL
            or "910B3" not in identity["chip"].upper()
            or identity["local"] != 0
            or identity["hf32"] is not False
            or identity["affinity"] != j["affinity"]
        ):
            raise ValueError(f"{name}: wrong historical job, stack or placement")
        for i, a in enumerate("ABC"):
            r = rows[a]
            if (
                r["issues"]
                or not same_input(r, rows["A"])
                or r["second"]["tokens"][0][pos - 1] != signature[i]
                or r["seed"] != seed
                or r["arm"] != a
                or r["second_input_sha256"]
                != turn.digest(r["prompt"] + r["first"]["tokens"][0] + r["suffix"])
            ):
                raise ValueError(f"{name}/{a}: historical evidence mismatch")
        diffs = pairs(rows)
        if any(
            diffs[a + b]
            != (
                dict(position=pos, a=signature["ABC".index(a)], b=signature["ABC".index(b)])
                if signature["ABC".index(a)] != signature["ABC".index(b)]
                else None
            )
            for a, b in PAIRS
        ):
            raise ValueError(f"{name}: historical first flip differs")
        a = rows["A"]
        if not all(
            a[s]["fia_calls"] == 0 and a[s]["hits"] == [0] and a["checks"][s + "_attention"]
            for s in ("first", "second")
        ):
            raise ValueError("A0/A1 shared control not established")
        refs[name] = dict(rows=rows, identity=identity)
        stage1[name] = dict(
            phase2=dict(
                source=file + ".json",
                arms={a: historical_facts(r) for a, r in rows.items()},
                pairs=diffs,
                numeric=data["numeric"],
            ),
            p107=p107_record(p107, name, seed, rows, m["weights"]),
        )
    return m, refs, stage1


def job(case, ref, label, trace=None):
    _, seed, card, pos, signature = CASES[case]
    identity = ref["identity"]
    return dict(
        name=f"{case}-" + ("detail-B0" if trace is not None else label),
        kind="turn-control",
        arm="B",
        policy=label[0],
        paged=label.endswith("1"),
        seed=seed,
        case=case,
        card=card,
        affinity=identity["affinity"],
        expected_identity={k: identity[k] for k in (*IDENTITY, "sha")},
        position=pos,
        competitors=list(dict.fromkeys(signature)),
        trace_position=trace,
    )


def checked(out, j, ref):
    raw = read(out / (j["name"] + ".json"))
    if (
        raw["status"] != "PASS"
        or raw["job"] != j
        or any(raw["identity"][k] != v for k, v in j["expected_identity"].items())
    ):
        reason = raw.get("data", {}).get("reason") or raw.get("reason", "worker identity mismatch")
        raise ValueError(f"{j['name']}: {reason}; see worker log")
    data = raw["data"]
    r = data["row"]
    old = ref["rows"][j["policy"]]
    if r["issues"] or not same_input(r, old):
        raise ValueError(f"{j['name']}: warm workload, first history or second input changed")
    for name in ("first", "second"):
        for k in ("hits", "prefill_batches", "chunks", "prefill_rows", "decode_sdpa_calls"):
            if r[name][k] != old[name][k]:
                raise ValueError(f"{j['name']}: {name} {k} differs")
        if j["paged"] and any(
            r[name][k] != old[name][k] for k in ("fia_calls", "prefill_sdpa_calls", "tokens")
        ):
            raise ValueError(f"{j['name']}: historical enabled path/output changed")
    if r["warm_input_sha256"] != old["warm_input_sha256"] or (
        j["policy"] == "C" and not data["life_verified"]
    ):
        raise ValueError(f"{j['name']}: warmup or lifecycle mismatch")
    return data


def operator_ok(rep):
    return (
        bool(rep)
        and all(rep["reproduced"].get(k) for k in ("fia", "sdpa"))
        and not any(rep[k]["bad"] for k in ("fia_fp64", "sdpa_fp64", "fia_sdpa"))
    )


def trace_ok(detail):
    rep = detail.get("replay", {})
    if rep.get("kind") == "linear":
        return rep["repeatable_isolated_difference"] and all(
            v["vs_fp64"]["bad"] == 0 for v in rep["arms"].values()
        )
    if rep.get("kind") == "sdpa":
        return (
            rep["reproduced"]
            and not any(v["sdpa_fp64"]["bad"] for v in rep["arms"].values())
            and rep["arms"]["prefill"].get("alternate_fia_fp64", {}).get("bad") == 0
        )
    return False


def assess(out, name, ref, *, preliminary=False):
    readouts = {label: checked(out, job(name, ref, label), ref) for label in LABELS}
    readouts["A0"] = readouts["A1"]
    comparisons = {}
    heads = {}
    for label in LABELS:
        at = readouts[label]["head"]
        heads[label] = at
    for mode in "01":
        for a, b in PAIRS:
            x, y = [readouts[k + mode] for k in (a, b)]
            comparisons[a + mode + "/" + b + mode] = first_diff(
                x["row"]["second"]["tokens"][0], y["row"]["second"]["tokens"][0]
            )
    aligned = {}
    for left, right in (
        ("A1", "B1"),
        ("A1", "C1"),
        ("B1", "C1"),
        ("A1", "B0"),
        ("A1", "C0"),
        ("B0", "C0"),
        ("B0", "B1"),
        ("C0", "C1"),
    ):
        left_head, right_head = [
            load_tensor(out / f"{name}-{label}" / "head.pt") for label in (left, right)
        ]
        same = left_head["history"] == right_head["history"]
        aligned[f"{left}/{right}"] = dict(
            same_history=same,
            **(
                {k: metric(left_head[k], right_head[k]) for k in ("hidden", "logits")}
                if same
                else {}
            ),
        )
    if not all(aligned[k]["same_history"] for k in ("A1/B1", "A1/C1", "B1/C1")):
        raise ValueError("historical flip occurred on unequal generation histories")
    samples = {k: operator_ok(readouts[k]["operator"]) for k in ("B1", "C1")}
    off = {k: v for k, v in comparisons.items() if k.startswith(("A0", "B0"))}
    still = any(off.values())
    pos = readouts["B0"]["scan"]["first_position"]
    if pos is None:
        pos = turn.CASES[name].prompt
    detail = {}
    detail_path = out / (name + "-detail-B0.json")
    if still and detail_path.exists():
        d = checked(out, job(name, ref, "B0", pos), ref)
        if d["row"]["second"]["tokens"] != readouts["B0"]["row"]["second"]["tokens"]:
            raise ValueError("instrumented B0 no longer reproduces its own control")
        detail = d["detail"]
    # A first-layer observation in B0 establishes a local mechanism, not the cause of an
    # A/B or A/C flip. In particular a long-case A outlier can persist with B0 == C0.
    association = {}
    for a, b in PAIRS:
        prev = comparisons[a + "1/" + b + "1"]
        now = comparisons[a + "0/" + b + "0"]
        if prev and not now:
            association[a + b] = "disappears_with_fia_disabled"
        elif prev and now:
            association[a + b] = (
                "persists_with_fia_disabled" if prev == now else "changes_with_fia_disabled"
            )
        elif now:
            association[a + b] = "new_difference_with_fia_disabled"
        else:
            association[a + b] = "equal_in_both"
    matches = {}
    for k in "BC":
        off_op = readouts[k + "0"]["operator"]
        on_op = readouts[k + "1"]["operator"]
        matches[k] = (
            off_op["qkv_sha"] == on_op["qkv_sha"]
            and off_op["sdpa_sha"] == on_op["recorded_sdpa_sha"]
        )
    scans = [readouts[k]["scan"] for k in ("B0", "C0")]
    source_link = scans[0]["decode_sha"] == scans[1]["decode_sha"] == scans[1]["second_sha"]
    if still and not detail and not preliminary:
        raise ValueError("conditional B0 trace missing; see worker log")
    links = {}
    for a, b in PAIRS:
        pair = a + b
        if association[pair] == "equal_in_both":
            links[pair] = "no_observed_difference"
        elif association[pair] == "disappears_with_fia_disabled" and any(
            matches[k] and not readouts[k + "1"]["operator"]["fia_sdpa"]["bitwise_equal"]
            for k in (a, b)
            if k != "A"
        ):
            links[pair] = "matched_fia_sdpa_sample_and_path_toggle"
        elif (
            pair == "BC"
            and association[pair] == "persists_with_fia_disabled"
            and source_link
            and trace_ok(detail)
        ):
            links[pair] = "local_decode_prefill_replay_and_C0_borrowed_bits"
        else:
            links[pair] = "unresolved_for_this_pair"
    archive = (
        all(samples.values())
        and all(matches.values())
        and source_link
        and "unresolved_for_this_pair" not in links.values()
    )
    return dict(
        correctness="DIAGNOSTIC",
        archive_supported=archive,
        pairs=comparisons,
        association=association,
        evidence_by_pair=links,
        matched_real_off_on_sample=matches,
        b0_decode_matches_c0_borrowed=source_link,
        head=heads,
        aligned_head_errors=aligned,
        life={k: readouts[k]["life_verified"] for k in ("C0", "C1")},
        routes={k: historical_facts(readouts[k]["row"])["routes"] for k in LABELS},
        sampled_fia_within_tolerance=samples,
        local_same_input_replay_confirmed=trace_ok(detail),
        b0_generated_kv_scan=readouts["B0"]["scan"],
        detail_needed=still,
        trace_position=pos,
        detail=detail,
        limits="Layer-zero evidence is local. Persistent pairs require pair-specific attribution.",
    )


def format_diff(d):
    return f"第 {d['position']} 位，{d['a']} → {d['b']}" if d else "完整输出相同"


def write_report(out, refs):
    cases = {}
    lines = [
        "# Phase2.4 B3 多轮生成 KV 数值诊断",
        "",
        "候选 7bf4733。A 为关缓存，B 仅发布 prompt，C 额外发布生成页。模型输出保留 DIAGNOSTIC。",
        "",
    ]
    for name, ref in refs.items():
        try:
            r = assess(out, name, ref)
            lines.extend(
                [f"## {name}", "", "| 配对 | FIA 开启 | FIA 关闭 | 证据关联 |", "|---|---|---|---|"]
            )
            for a, b in PAIRS:
                on, off = [format_diff(r["pairs"][a + s + "/" + b + s]) for s in "10"]
                lines.append(f"| {a}/{b} | {on} | {off} | {r['evidence_by_pair'][a + b]} |")
            lines.extend(
                [
                    "",
                    "| 臂 | 位置 | argmax | 两候选分数 | top-2 margin |",
                    "|---|---:|---:|---|---:|",
                ]
            )
            for arm, head in r["head"].items():
                scores = ", ".join(f"{k}={v:g}" for k, v in head["scores"].items())
                lines.append(
                    f"| {arm} | {head['position']} | {head['argmax']} | {scores} |"
                    f" {head['margin']:g} |"
                )
            lines.extend(
                [
                    "",
                    f"C0、C1 四时点新增生成页内容和身份核查为 {r['life']}。",
                    f"B0 decode 与 C0 借页首层一致： {r['b0_decode_matches_c0_borrowed']}。",
                    f"两臂 HIT 采样输入与 SDPA 输出一致： {r['matched_real_off_on_sample']}。",
                    f"原容差内的算子重放为 {r['sampled_fia_within_tolerance']}。",
                ]
            )
            if r["detail_needed"]:
                observed = r["detail"].get("first_observed")
                lines.extend(
                    [
                        f"关闭 FIA 后仍有分歧，比较绝对位置 {r['trace_position']} 的首层窗口。",
                        f"首个观测差异为 {observed}，固定输入重放确认度见 summary.json。",
                    ]
                )
            lines.extend(
                [
                    (
                        "已满足本轮归档条件。"
                        if r["archive_supported"]
                        else "保留未定位项。请按配对查看证据，单层差异无法直接解释其他臂的翻转。"
                    ),
                    "",
                ]
            )
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            r = dict(correctness="DIAGNOSTIC", archive_supported=False, error=str(exc))
            lines.extend([f"## {name}", "", str(exc), ""])
        cases[name] = r
    save(
        out / "summary.json",
        dict(
            correctness="DIAGNOSTIC",
            archive_supported=all(r["archive_supported"] for r in cases.values()),
            cases=cases,
        ),
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return not any(r.get("error") for r in cases.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("inspect", "run", "report"))
    for key in ("source", "candidate", "p107", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=key == "out")
    args = p.parse_args()
    out = args.out.resolve()
    if args.mode == "report":
        if not write_report(out, read(out / "references.json")):
            raise SystemExit(1)
        return
    if not args.source:
        p.error("supply the Phase2 B3 npu directory with --source")
    m, refs, history = inventory(args.source.resolve(), args.p107)
    if args.mode == "inspect":
        out.mkdir(parents=True, exist_ok=False)
        save(out / "history.json", history)
        print(out / "history.json")
        return
    if not args.candidate:
        p.error("run requires --candidate")
    core = args.candidate.resolve()
    ckpt = (args.checkpoint or Path(m["checkpoint"])).resolve()
    if (
        git(core, "rev-parse", "HEAD") != FINAL
        or git(core, "status", "--porcelain", "--", "vllm_rlt")
        or fingerprint(ckpt) != m["weights"]
    ):
        p.error("runtime or checkpoint fingerprint differs")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "references.json", refs)
    save(out / "history.json", history)
    save(
        out / "manifest.json",
        dict(
            checkpoint=str(ckpt),
            weights=m["weights"],
            revisions=m["revisions"],
            harness=git(ROOT, "rev-parse", "HEAD"),
            argv=sys.argv,
            runtime=str(core),
        ),
    )

    def lane(name):
        ref = refs[name]
        for label in LABELS:
            j = job(name, ref, label)
            run_lane(out, core, ckpt, [j])
            checked(out, j, ref)
        # Refuse extra work on unverified controls, missing inputs, or failed lifecycle checks.
        state = assess(out, name, ref, preliminary=True)
        if state["detail_needed"]:
            run_lane(out, core, ckpt, [job(name, ref, "B0", state["trace_position"])])

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(lane, name) for name in CASES]
        for f in futures:
            try:
                f.result()
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                print(exc, file=sys.stderr)
    if not write_report(out, refs):
        raise SystemExit(1)
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
