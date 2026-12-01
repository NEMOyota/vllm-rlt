"""Inspect the two original W4 OFF audits; optionally run the missing candidate OFF/FIA-off arm."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.ascend_phase2.plan import BASE, FINAL
from benchmarks.ascend_phase2.report import compare_outputs
from benchmarks.incremental_prefix_hash import git, save

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ("card", "local", "chip", "affinity", "cann", "torch", "torch_npu", "hf32")


def read(path):
    return json.loads(path.read_text())


def controls(data):
    cfg = data["config"]
    return {
        **cfg,
        "execution": {k: v for k, v in cfg["execution"].items() if k != "ascend_paged_prefill"},
    }


def summarize(audits):
    ref = audits["A"]
    checks = []
    arms = {}
    spans = {f"target-{i}": [[s, 256] for s in range(0, 4096, 256)] for i in range(32)}
    for label, row in audits.items():
        if "data" not in row:
            raise ValueError(f"{label} audit unavailable: {row.get('reason', row.get('status'))}")
        d = row["data"]
        cfg = d["config"]
        use_fia = cfg["execution"].get("ascend_paged_prefill")
        same = {
            "completed": row["status"] == "PASS",
            "w4_off": row["job"]["case"] == "W4"
            and row["job"]["arm"] == ("A" if label == "A" else "B"),
            "revision": row["identity"]["sha"] == (BASE if label == "A" else FINAL),
            "device_and_stack": all(row["identity"][k] == ref["identity"][k] for k in IDENTITY),
            "workload": [
                cfg[k]
                for k in ("pool", "resident_limit", "budget", "block", "chunk", "precision", "hf32")
            ]
            == [5280, 32, 1024, 16, 256, "bf16", False],
            "config": controls(d) == controls(ref["data"]),
            "input": d["input_sha"] == ref["data"]["input_sha"],
            "off": d["hits"] == [0] * 32
            and d["drain"]["cache_entries"] == 0
            and d["primer_s"] == 0,
            "partition": d["spans"] == spans
            and d["rows"] == 131072
            and d["chunks"] == 512
            and d["prefill_batches"] == ref["data"]["prefill_batches"],
            "full_outputs": len(d["outputs"]) == 32
            and all(
                len(o["ids"]) == 128 and o["depths"] == [4] * 128 and o["finish"] == "length"
                for o in d["outputs"]
            ),
            "released": d["drain"]["free_blocks"] == 5280 and not d["drain"]["issues"],
            "fia_setting": use_fia is {"A": None, "B0": False, "B1": True}[label],
            "disabled_fia_calls": label == "B1" or d["fia"] == 0,
        }
        checks.extend(f"{label}.{k}" for k, ok in same.items() if not ok)
        arms[label] = dict(
            config=cfg,
            paged_prefill=use_fia,
            fia=d["fia"],
            sdpa=d["sdpa"],
            prefill_batches=d["prefill_batches"],
            input_sha=d["input_sha"],
            identity=row["identity"],
        )

    pairs = {}
    for left, right in (("A", "B1"), ("A", "B0"), ("B0", "B1")):
        if left not in audits or right not in audits:
            continue
        x, y = (audits[k]["data"]["outputs"] for k in (left, right))
        mismatches = {}
        for i, (p, q) in enumerate(zip(x, y)):
            left_ids, right_ids = p["ids"], q["ids"]
            n = sum(a != b for a, b in zip(left_ids, right_ids)) + abs(
                len(left_ids) - len(right_ids)
            )
            if n:
                mismatches[i] = n
        pairs[f"{left}/{right}"] = dict(
            differing_token_counts=mismatches,
            first=compare_outputs(x, y),
            differing_requests=[i for i, (p, q) in enumerate(zip(x, y)) if p != q],
        )
    expected = dict(request=6, field="ids", position=9, a=198, b=447)
    if checks:
        finding = "invalid_controls"
    elif pairs["A/B1"]["first"] != expected:
        finding = "historical_signature_not_reproduced"
    elif not arms["B1"]["fia"]:
        finding = "no_fia_in_target_window"
    elif "B0" not in audits:
        finding = "fia_observed_missing_same_revision_control"
    elif pairs["A/B0"]["first"] is None:
        finding = "switch_reproduces_difference_on_candidate"
    elif pairs["B0/B1"]["first"] is None:
        finding = "difference_persists_with_fia_disabled"
    else:
        finding = "partial_or_different_signature"
    return dict(finding=finding, failed_checks=checks, arms=arms, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="original phase2 NPU result directory"
    )
    p.add_argument("--b0", type=Path, help="inspect an existing W4-B0.json")
    p.add_argument("--candidate", type=Path, help="run B0 with this frozen 7bf4733 checkout")
    p.add_argument("--out", type=Path, help="new directory for a B0 run")
    p.add_argument("--checkpoint", type=Path, help="override a relocated checkpoint directory")
    args = p.parse_args()
    if bool(args.out) != bool(args.candidate) or (args.b0 and args.candidate):
        p.error("pair --out with --candidate to run, or use --b0 to inspect")
    audits = {
        label: read(args.source / f"W4-audit-{arm}.json")
        for label, arm in (("A", "A"), ("B1", "B"))
    }
    if args.candidate:
        initial = summarize(audits)
        if initial["finding"] != "fia_observed_missing_same_revision_control":
            raise SystemExit(json.dumps(initial, indent=2))
        from benchmarks.ascend_prefix_resident_capacity import fingerprint

        m = read(args.source / "manifest.json")
        candidate = args.candidate.resolve()
        if (
            m["revisions"]["candidate"] != FINAL
            or m["revisions"]["upstream"] != BASE
            or git(candidate, "rev-parse", "HEAD") != FINAL
            or git(candidate, "status", "--porcelain", "--", "vllm_rlt")
        ):
            raise ValueError("frozen runtime mismatch")
        checkpoint = (args.checkpoint or Path(m["checkpoint"])).resolve()
        if fingerprint(checkpoint) != m["weights"]:
            raise ValueError("checkpoint fingerprint changed")
        m["checkpoint"] = str(checkpoint)
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        job = {**audits["B1"]["job"], "kind": "w4-off-no-fia", "name": "W4-B0"}
        m.update(
            jobs=[job],
            diagnostic_harness=git(ROOT, "rev-parse", "HEAD"),
            original_results=str(args.source.resolve()),
        )
        save(out / "manifest.json", m)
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
            VLLM_RLT_OURO_CHECKPOINT=str(checkpoint),
        )
        with (out / "W4-B0.log").open("w") as log:
            subprocess.run(
                cmd, cwd=candidate, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        args.b0 = out / "W4-B0.json"
    if args.b0:
        audits["B0"] = read(args.b0)
    result = summarize(audits)
    if args.out:
        save(args.out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
