"""One B3 c4_h1 forensic comparison against the saved 48caa23 controls."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.ascend_phase2.hit_controls import PROBES, check_row, compare_case, run_lane
from benchmarks.ascend_phase2.w4_off import FINAL, IDENTITY, ROOT, read
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.c4_op_replay import load_tensor
from benchmarks.incremental_prefix_hash import git, save
from benchmarks.w4_fia_replay import metric, sha

PROBE = PROBES[0]
ARMS = ("C0", "D0")


def validate(raw, old, label):
    if raw["status"] != "PASS":
        raise ValueError(f"{label}: {raw.get('reason', raw['status'])}; see worker log")
    data, previous = raw["data"], old["data"]
    keys = (
        "input_sha",
        "fixture_sha",
        "outputs",
        "hits",
        "rows",
        "chunks",
        "spans",
        "prefill",
        "config",
        "primer_hits",
        "primer_input_sha",
        "sdpa",
        "fia",
    )
    issues = [f"{label}: historical {k}" for k in keys if data[k] != previous[k]]
    if any(raw["identity"][k] != old["identity"][k] for k in (*IDENTITY, "sha")):
        issues.append(f"{label}: device/runtime")
    t = data["trace"]
    if (
        not check_row(data, PROBE, label)
        or t["logits"]["argmax"] != data["outputs"][3]["ids"][0]
        or t["logits"]["argmax"] != (532 if label == "C0" else 30)
        or t["prompt"] != t["embedded_ids"]
        or t["visits"] != list(range(96))
        or set(t["pages"]) != {"0", "1", "2", "3"}
    ):
        issues.append(f"{label}: prompt, completion, first greedy token or visit coverage")
    for depth, audit in t["pages"].items():
        issues.extend(
            f"{label}: depth {depth} {name}" for name, ok in audit["checks"].items() if not ok
        )
    issues.extend(f"{label}: {e}" for e in t["operand_errors"])
    return issues


def compare_stages(left, right):
    if list(left) != list(right):
        raise ValueError("unaligned stage order")
    tested = []
    first = None
    for name, x in left.items():
        y = right[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"unaligned target operands at {name}")
        equal = sha(x) == sha(y)
        tested.append(dict(stage=name, equal=equal))
        if not equal:
            first = dict(stage=name, metrics=metric(x, y), target_sha=[sha(x), sha(y)])
            break
    return tested, first


def run(args):
    source, core, out = (p.resolve() for p in (args.controls, args.candidate, args.out))
    manifest = read(source / "manifest.json")
    checkpoint = (args.checkpoint or Path(manifest["checkpoint"])).resolve()
    if (
        manifest["revisions"]["candidate"] != FINAL
        or git(core, "rev-parse", "HEAD") != FINAL
        or git(core, "status", "--porcelain", "--", "vllm_rlt")
        or not manifest["diagnostic_harness"].startswith("48caa23")
        or fingerprint(checkpoint) != manifest["weights"]
    ):
        raise ValueError("frozen runtime, control harness or checkpoint fingerprint mismatch")
    refs = read(source / "references.json")[PROBE.case]
    past = compare_case(source, PROBE, refs)
    if past.get("finding") != "same_hit_divergence_with_paged_fia_disabled" or past["issues"]:
        raise ValueError("historical c4_h1 controls are incomplete or have a different signature")
    old = {a: read(source / f"c4_h1-{a}.json") for a in ARMS}
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "manifest.json",
        dict(
            manifest,
            checkpoint=str(checkpoint),
            controls=str(source),
            runtime=str(core),
            harness=git(ROOT, "rev-parse", "HEAD"),
            argv=sys.argv,
        ),
    )
    report = dict(status="INCOMPLETE", correctness="DIAGNOSTIC", checks=[], issues=[], windows=[])
    save(out / "summary.json", report)

    def pair(prefix, start, stop, selected=None):
        jobs = [
            dict(
                old[a]["job"],
                kind="c4-trace",
                name=f"{prefix}-{a}",
                start=start,
                stop=stop,
                selected=selected,
            )
            for a in ARMS
        ]
        run_lane(out, core, checkpoint, jobs)
        dirs = [out / j["name"] for j in jobs]
        traces = []
        for label, folder in zip(ARMS, dirs, strict=True):
            raw = read(folder.with_suffix(".json"))
            report["issues"].extend(validate(raw, old[label], label))
            traces.append(raw["data"]["trace"])
        if traces[0]["prompt"] != traces[1]["prompt"]:
            report["issues"].append("different target prompt")
        report["windows"].append(
            dict(prefix=prefix, visits=[start, stop], workers=[d.name for d in dirs])
        )
        report["logits"] = {k: t["logits"] for k, t in zip(ARMS, traces, strict=True)}
        heads = [load_tensor(p / "head.pt") for p in dirs]
        report["head_error"] = {k: metric(heads[0][k], heads[1][k]) for k in ("logits", "hidden")}
        if report["issues"]:
            raise ValueError("interface or historical control check failed")
        return dirs

    try:
        start = 0
        while start <= args.through_visit:
            stop = min(start + (1 if start == 0 else 4), args.through_visit + 1)
            dirs = pair(f"screen-{start}", start, stop)
            tested, first = compare_stages(*(load_tensor(p / "rows.pt") for p in dirs))
            report["checks"].extend(tested)
            report["first_observed_difference"] = first
            if first:
                break
            start = stop
        if first:
            stage = first["stage"]
            idx, name = stage.split("/", 1)
            if name == "sdpa" or name.endswith("_proj"):
                dirs = pair("freeze", int(idx), int(idx) + 1, stage)
                if [sha(load_tensor(p / "rows.pt")[stage]) for p in dirs] != first["target_sha"]:
                    raise ValueError("selected stage changed between screen and freeze")
                env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="3")
                cpus = ",".join(map(str, old["C0"]["job"]["affinity"]))
                subprocess.run(
                    [
                        "taskset",
                        "-c",
                        cpus,
                        sys.executable,
                        str(ROOT / "benchmarks/c4_op_replay.py"),
                        *(str(p / "call.pt") for p in dirs),
                        "--out",
                        str(out / "replay.json"),
                    ],
                    env=env,
                    check=True,
                )
                rep = read(out / "replay.json")
                report["replay"] = dict(
                    file="replay.json",
                    kind=rep["kind"],
                    reproduced=rep["repeatable_isolated_difference"],
                )
                report["finding"] = (
                    "isolated_fixed_input_difference"
                    if rep["repeatable_isolated_difference"]
                    else "isolated_attribution_unconfirmed"
                )
            else:
                report["finding"] = "first_difference_at_other_boundary"
        else:
            report["finding"] = "equal_through_requested_window"
        report["status"] = "DIAGNOSTIC"
    except Exception as exc:
        report["issues"].append(str(exc))
        raise
    finally:
        save(out / "summary.json", report)
        print(out / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "candidate", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--through-visit",
        type=int,
        choices=range(96),
        metavar="0..95",
        default=0,
        help="optional bounded search through depth*24+layer; stops on first difference",
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
