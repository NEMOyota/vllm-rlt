"""Drive the isolated W4 operator investigation on the original B3 card."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from benchmarks.ascend_phase2.plan import FINAL
from benchmarks.ascend_phase2.report import compare_outputs
from benchmarks.ascend_phase2.w4_off import IDENTITY, ROOT, read, summarize
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.incremental_prefix_hash import git, save
from benchmarks.w4_fia_replay import metric


def controls(out, mode, expected):
    run = read(out / f"{mode}.json")
    data = run["data"]
    checks = []
    for k in (*IDENTITY, "sha"):
        if run["identity"][k] != expected["identity"][k]:
            checks.append(k)
    for k in (
        "input_sha",
        "config",
        "hits",
        "spans",
        "rows",
        "chunks",
        "prefill_batches",
        "fia",
        "sdpa",
    ):
        if data[k] != expected["data"][k]:
            checks.append(k)
    if data["drain"]["free_blocks"] != 5280 or data["drain"]["cache_entries"]:
        checks.append("drain")
    if mode in ("B0", "B1") and compare_outputs(data["outputs"], expected["data"]["outputs"]):
        checks.append("full output vs uninstrumented control")
    trace = read(out / mode / "trace.json")
    logits = trace["logits"]
    tokens = data["outputs"][6]["ids"]
    if not logits or logits["history"] != tokens[:8] or logits["argmax"] != tokens[8]:
        checks.append("CODA row/history/selection")
    return checks


def compare(out, mode):
    a, b = (read(out / label / "trace.json") for label in ("B0", mode))
    same_schedule = a["schedule"] == b["schedule"]
    left, right = a["records"], b["records"]
    loc = ("step", "start", "depth", "layer", "rows")
    aligned = len(left) == len(right) and all(
        all(i[k] == j[k] for k in loc) for i, j in zip(left, right)
    )
    earliest = {}
    by_phase = {}
    if same_schedule and aligned:
        for i, j in zip(left, right, strict=True):
            for k in ("hidden_in", "query", "key", "value", "attention", "hidden_out"):
                if i[k] != j[k]:
                    phase = a["schedule"][i["step"] - 1][0]
                    observation = {
                        **{x: i[x] for x in loc},
                        "phase": phase,
                        "fia": j.get("fia", False),
                    }
                    earliest.setdefault(k, observation)
                    by_phase.setdefault(phase, {}).setdefault(k, observation)
    logit_files = [
        torch.load(out / label / "logits.pt", map_location="cpu", weights_only=True)
        for label in ("B0", mode)
    ]
    hist = logit_files[0]["history"] == logit_files[1]["history"]
    outs = [read(out / f"{label}.json")["data"]["outputs"] for label in ("B0", mode)]
    result = dict(
        same_schedule=same_schedule,
        aligned_layer_records=aligned,
        same_first_eight=hist,
        earliest_observed=earliest,
        earliest_by_phase=by_phase,
        first_same_input_shadow_difference=b["first_same_input_difference"],
        audited_calls=b["audited_calls"],
        replaced_target_slices=b["replacements"],
        logits=[a["logits"], b["logits"]],
        logits_error=metric(*(x["logits"] for x in logit_files)),
        lm_head_input_error=metric(*(x["hidden"] for x in logit_files)),
        output_vs_B0=compare_outputs(*outs),
    )
    result["target_ninth_restored"] = hist and a["logits"]["argmax"] == b["logits"]["argmax"] == 198
    return result


def launch(mode, out, baseline, original, m, candidate, selected):
    expected = baseline if mode == "B0" else original
    d = out / mode
    d.mkdir()
    job = dict(expected["job"], name=mode, kind="w4-operator", mode=mode, selected=selected)
    affinity = ",".join(map(str, job["affinity"]))
    cmd = [
        "taskset",
        "-c",
        affinity,
        sys.executable,
        str(ROOT / "benchmarks/ascend_phase2/worker.py"),
        str(out),
        json.dumps(job),
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(candidate),
        ASCEND_RT_VISIBLE_DEVICES=str(job["card"]),
        VLLM_RLT_OURO_CHECKPOINT=m["checkpoint"],
    )
    save(d / "command.json", dict(cmd=cmd, checkout=str(candidate), physical_card=job["card"]))
    with (d / "worker.log").open("w") as log:
        ret = subprocess.run(
            cmd, cwd=candidate, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    if ret:
        raise SystemExit(f"{mode} worker failed ({ret}); see {d}/worker.log")
    checks = controls(out, mode, expected)
    if checks:
        save(d / "summary.json", dict(arm=mode, failed_checks=checks))
        raise SystemExit(f"{mode}: {checks}; evidence preserved")
    if mode != "B0":
        record = compare(out, mode)
        if not record["same_schedule"] or not record["aligned_layer_records"]:
            checks.append("execution trace")
        if not record["audited_calls"]:
            checks.append("no FIA call processed target")
        if mode == "B1" and not record["same_first_eight"]:
            checks.append("unmatched generation history")
        if mode in ("one", "all"):
            expected_replacements = 1 if mode == "one" else record["audited_calls"]
            if record["replaced_target_slices"] != expected_replacements:
                checks.append("wrong number of target-row interventions")
    else:
        record = {}
    save(d / "summary.json", dict(arm=mode, failed_checks=checks, **record))
    if checks:
        raise SystemExit(f"{mode}: {checks}; evidence preserved")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("capture", "one", "all"))
    p.add_argument("--audit", type=Path, required=True, help="original Phase2 npu directory")
    p.add_argument("--b0", type=Path, required=True, help="3617182 w4-b0-check directory")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    cand = args.candidate.resolve()
    raw = {
        k: read(path)
        for k, path in dict(
            A=args.audit / "W4-audit-A.json",
            B0=args.b0 / "W4-B0.json",
            B1=args.audit / "W4-audit-B.json",
        ).items()
    }
    if summarize(raw)["finding"] != "switch_reproduces_difference_on_candidate":
        p.error("source audits did not reproduce the W4 control")
    m = read(args.audit / "manifest.json")
    ckpt = (args.checkpoint or Path(m["checkpoint"])).resolve()
    if (
        git(cand, "rev-parse", "HEAD") != FINAL
        or git(cand, "status", "--porcelain", "--", "vllm_rlt")
        or fingerprint(ckpt) != m["weights"]
    ):
        p.error("runtime or weights changed")
    ident = raw["B1"]["identity"]
    if "910B3" not in ident["chip"].upper() or str(ident["card"]) != "3":
        p.error(f"source audit is not the B3/card-3 case: {ident}")
    out = args.out.resolve()
    m.update(
        checkpoint=str(ckpt),
        diagnostic_harness=git(ROOT, "rev-parse", "HEAD"),
        original_audit=str(args.audit.resolve()),
        original_b0=str(args.b0.resolve()),
    )
    if args.stage == "capture":
        out.mkdir(parents=True, exist_ok=False)
        save(out / "manifest.json", m)
        modes = ["B0", "B1"]
        selected = None
    else:
        old = read(out / "manifest.json")
        if any(
            m[k] != old[k]
            for k in ("diagnostic_harness", "weights", "original_audit", "original_b0")
        ):
            p.error("intervention provenance differs from capture")
        capture = read(out / "B1/summary.json")
        if capture["failed_checks"]:
            p.error("capture control checks failed")
        modes = [args.stage]
        selected = capture["first_same_input_shadow_difference"]
        if args.stage == "one" and selected is None:
            p.error(
                "no target-row shadow difference found; inspect the cross-arm layer report first"
            )
    for mode in modes:
        launch(mode, out, raw["B0"], raw["B1"], m, cand, selected)
        print(out / mode / "summary.json", flush=True)


if __name__ == "__main__":
    main()
