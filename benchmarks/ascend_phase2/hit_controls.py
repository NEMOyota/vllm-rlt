"""Phase2.3: six B3 cache-hit controls, paired with the original C/D matrix outputs."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

from benchmarks.ascend_phase2.fixtures import FULL, OUTPUTS
from benchmarks.ascend_phase2.plan import FINAL
from benchmarks.ascend_phase2.report import compare_outputs
from benchmarks.ascend_phase2.w4_off import IDENTITY, ROOT, read
from benchmarks.incremental_prefix_hash import git, save


@dataclass(frozen=True)
class Probe:
    case: str
    seed: int
    card: str
    request: int
    position: int  # one-based generated token
    cold: int
    hit: int
    pool_blocks: int  # original matrix budget


PROBES = (
    Probe("c4_h1", 421559278, "3", 3, 1, 532, 30, 200),
    Probe("edge_p17", 355234819, "2", 0, 4, 447, 302, 24),
    Probe("total512_p128", 114281796, "0", 0, 9, 302, 447, 264),
)
PAIRS = (("C1", "D1"), ("C0", "C1"), ("C0", "D0"), ("D0", "D1"))


@contextmanager
def observe_target(e):
    """Only count actual SDPA host calls during target prefill; keep every request in place."""
    from vllm_rlt.kernels import ascend_attention

    cache = e.cache_manager
    rows = []
    submit = e.executor.submit
    attend = ascend_attention._attend

    def submit_batch(batch):
        if batch.phase.value != "prefill":
            return submit(batch)
        ranges = []
        offset = 0
        for item in batch.requests:
            start, n = item.token_start, item.token_count
            ranges.append(
                dict(
                    request_id=item.request.request_id,
                    absolute_start=start,
                    q=n,
                    kv=start + n,
                    packed_start=offset,
                    packed_end=offset + n,
                )
            )
            offset += n
        shapes = Counter()

        def measured(q, k, v, mask=None, *, is_causal=False):
            result = attend(q, k, v, mask, is_causal=is_causal)
            shapes[
                tuple(q.shape),
                tuple(k.shape),
                tuple(v.shape),
                None if mask is None else tuple(mask.shape),
                is_causal,
            ] += 1
            return result

        with patch.object(ascend_attention, "_attend", measured):
            ticket = submit(batch)
        rows.append(
            dict(
                requests=ranges,
                sdpa_calls=sum(shapes.values()),
                sdpa_shapes=[
                    dict(q=q, k=k, v=v, mask=m, is_causal=causal, count=n)
                    for (q, k, v, m, causal), n in shapes.items()
                ],
            )
        )
        return ticket

    with patch.object(e.executor, "submit", submit_batch):
        yield dict(
            prefill=rows,
            config=dict(
                block=cache.block_size,
                pool=cache.num_blocks,
                prefix_cache=cache.enable_prefix_caching,
                paged_prefill=e.execution_config.ascend_paged_prefill,
                packed_prefill=e.execution_config.packed_prefill,
                scheduler=asdict(e.scheduler.config),
            ),
        )


def expected(p, arm):
    case = FULL[p.case]
    hits = list(case.starts("reuse" if arm.startswith("D") else "miss").values())
    return hits, case.count * (case.prefix + case.suffix) - sum(hits)


def check_row(data, p, arm):
    hits, rows = expected(p, arm)
    return (
        data["hits"] == data["expected_hits"] == hits
        and data["rows"] == rows
        and len(data["outputs"]) == len(hits)
        and all(
            len(o["ids"]) == OUTPUTS and o["depths"] == [4] * OUTPUTS and o["finish"] == "length"
            for o in data["outputs"]
        )
    )


def historical(source, p):
    refs = {}
    for arm in ("C", "D"):
        name = f"seed-{p.seed}-{arm}"
        raw = read(source / (name + ".json"))
        if raw["status"] != "PASS":
            raise ValueError(f"{name}: incomplete source matrix ({raw['status']})")
        ident, j = raw["identity"], raw["job"]
        if (
            j["kind"] != "matrix"
            or j["arm"] != arm
            or j["seed"] != p.seed
            or ident["sha"] != FINAL
            or "910B3" not in ident["chip"].upper()
            or str(ident["card"]) != p.card
            or str(j["card"]) != p.card
            or ident["local"] != 0
            or ident["hf32"] is not False
            or j["affinity"] != ident["affinity"]
        ):
            raise ValueError(f"{name}: original B3 matrix identity mismatch")
        data = raw["data"][p.case]
        if not check_row(data, p, arm) or data["fia"] != (96 if arm == "D" else 0):
            raise ValueError(f"{name}/{p.case}: unexpected historical structure")
        refs[arm + "1"] = dict(source=name + ".json", data=data, identity=ident)
    c, d = refs["C1"], refs["D1"]
    if (
        any(c["identity"][k] != d["identity"][k] for k in IDENTITY)
        or any(c["data"][k] != d["data"][k] for k in ("input_sha", "fixture_sha"))
        or compare_outputs(c["data"]["outputs"], d["data"]["outputs"])
        != dict(request=p.request, field="ids", position=p.position, a=p.cold, b=p.hit)
    ):
        raise ValueError(f"{p.case}: original controls or divergence signature changed")
    return refs


def jobs(p, refs):
    return [
        dict(
            name=f"{p.case}-{arm}0",
            kind="hit-control",
            arm=arm,
            case=p.case,
            seed=p.seed,
            card=p.card,
            affinity=refs[arm + "1"]["identity"]["affinity"],
            expected_identity={k: refs[arm + "1"]["identity"][k] for k in (*IDENTITY, "sha")},
        )
        for arm in ("C", "D")
    ]


def run_lane(out, candidate, checkpoint, lane):
    for j in lane:
        name = j["name"]
        cmd = [
            "taskset",
            "-c",
            ",".join(map(str, j["affinity"])),
            sys.executable,
            str(ROOT / "benchmarks/ascend_phase2/worker.py"),
            str(out),
            json.dumps(j),
        ]
        env = dict(
            os.environ,
            PYTHONPATH=str(candidate),
            ASCEND_RT_VISIBLE_DEVICES=j["card"],
            VLLM_RLT_OURO_CHECKPOINT=str(checkpoint),
        )
        print(f"NPU {j['card']} starting {name}", flush=True)
        with (out / (name + ".log")).open("w") as log:
            try:
                subprocess.run(
                    cmd, cwd=candidate, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                save(
                    out / (name + ".json"),
                    dict(job=j, status="INCOMPLETE", reason=str(exc), log=name + ".log"),
                )


def compare_case(out, p, refs):
    arms = {k: v["data"] for k, v in refs.items()}
    issues = []
    for expected_job in jobs(p, refs):
        arm = expected_job["arm"]
        label = arm + "0"
        path = out / f"{p.case}-{label}.json"
        if not path.exists():
            issues.append(f"{label}: missing worker output")
            continue
        raw = read(path)
        if raw["status"] != "PASS":
            issues.append(f"{label}: {raw.get('reason', raw['status'])}; see {path.stem}.log")
            continue
        data = raw["data"]
        arms[label] = data
        ref = refs[arm + "1"]
        if raw["job"] != expected_job or any(
            raw["identity"][k] != ref["identity"][k] for k in (*IDENTITY, "sha")
        ):
            issues.append(f"{label}: placement, runtime or environment changed")
        if any(
            data[k] != ref["data"][k] for k in ("input_sha", "fixture_sha", "hits", "rows")
        ) or not check_row(data, p, label):
            issues.append(f"{label}: fixture, hit, row or completion mismatch")
        cfg = data["config"]
        if (
            not cfg["prefix_cache"]
            or cfg["paged_prefill"]
            or not cfg["packed_prefill"]
            or data["fia"] != 0
            or data["primer_hits"] != [0]
        ):
            issues.append(f"{label}: unexpected cache, primer or paged FIA state")
        case = FULL[p.case]
        capacity = case.prefix + case.suffix + OUTPUTS - 1
        scheduler = cfg["scheduler"]
        if (
            cfg["block"] != 16
            or cfg["pool"] != p.pool_blocks
            or scheduler["max_num_seqs"] != case.count
            or scheduler["prefill_chunk_size"] != capacity
            or scheduler["max_num_batched_tokens"] != case.count * capacity
        ):
            issues.append(f"{label}: frozen KV pool or scheduler budget changed")
        prefill = data["prefill"]
        n = sum(b["sdpa_calls"] for b in prefill)
        if (
            not n
            or n > data["sdpa"]
            or sum(r["q"] for b in prefill for r in b["requests"]) != data["rows"]
        ):
            issues.append(f"{label}: prefill accounting mismatch")
    if issues:
        return dict(status="INCOMPLETE", issues=issues)
    if arms["C0"]["config"] != arms["D0"]["config"]:
        return dict(status="INCOMPLETE", issues=["runtime configuration differs between C0 and D0"])

    comparisons = {}
    for left, right in PAIRS:
        x, y = arms[left]["outputs"], arms[right]["outputs"]
        diff = compare_outputs(x, y)
        comparisons[f"{left}/{right}"] = dict(
            equal=diff is None,
            first_difference=diff,
            differing_positions={
                f"target-{i}": [
                    j for j, (u, v) in enumerate(zip(a["ids"], b["ids"], strict=True), 1) if u != v
                ]
                for i, (a, b) in enumerate(zip(x, y, strict=True))
                if a["ids"] != b["ids"]
            },
        )
    if not comparisons["C0/C1"]["equal"]:
        finding = "miss_control_changed"
    elif comparisons["C0/D0"]["equal"]:
        finding = "hit_divergence_only_with_paged_fia_enabled"
    elif comparisons["D0/D1"]["equal"]:
        finding = "same_hit_divergence_with_paged_fia_disabled"
    else:
        finding = "hit_divergence_persists_but_changes_with_fia"
    evidence = {}
    for label, data in arms.items():
        evidence[label] = dict(
            hits=data["hits"],
            rows=data["rows"],
            fia=data["fia"],
            sdpa=data.get("sdpa"),
            prefill_sdpa=sum(b["sdpa_calls"] for b in data["prefill"])
            if "prefill" in data
            else None,
            chunks=data.get("chunks"),
            focus_token=data["outputs"][p.request]["ids"][p.position - 1],
        )
    return dict(
        status="DIAGNOSTIC",
        issues=[],
        finding=finding,
        focus=asdict(p),
        arms=evidence,
        comparisons=comparisons,
    )


def report(out):
    refs = read(out / "references.json")
    results = {p.case: compare_case(out, p, refs[p.case]) for p in PROBES}
    valid = all(not row["issues"] for row in results.values())
    save(out / "summary.json", dict(controls_complete=valid, cases=results))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "case",
                "seed",
                "card",
                "request",
                "position_1based",
                "C0_id",
                "D0_id",
                "C1_id",
                "D1_id",
                "status",
                "finding",
                "issues",
            )
        )
        for p in PROBES:
            row = results[p.case]
            w.writerow(
                (
                    p.case,
                    p.seed,
                    p.card,
                    f"target-{p.request}",
                    p.position,
                    *(
                        row.get("arms", {}).get(a, {}).get("focus_token")
                        for a in ("C0", "D0", "C1", "D1")
                    ),
                    row["status"],
                    row.get("finding"),
                    " | ".join(row["issues"]),
                )
            )
    print(out / "summary.csv")
    return valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "report"))
    parser.add_argument("--source", type=Path, help="original phase2-910B3/npu directory")
    parser.add_argument("--candidate", type=Path, help="frozen 7bf4733 checkout")
    parser.add_argument("--checkpoint", type=Path, help="override a relocated weights directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "run":
        from benchmarks.ascend_prefix_resident_capacity import fingerprint

        if not args.source or not args.candidate:
            parser.error("run requires --source and --candidate")
        m = read(args.source / "manifest.json")
        candidate = args.candidate.resolve()
        checkpoint = (args.checkpoint or Path(m["checkpoint"])).resolve()
        if (
            m["revisions"]["candidate"] != FINAL
            or git(candidate, "rev-parse", "HEAD") != FINAL
            or git(candidate, "status", "--porcelain", "--", "vllm_rlt")
            or fingerprint(checkpoint) != m["weights"]
        ):
            parser.error("frozen runtime or checkpoint fingerprint mismatch")
        refs = {p.case: historical(args.source, p) for p in PROBES}
        lanes = [jobs(p, refs[p.case]) for p in PROBES]
        out.mkdir(parents=True, exist_ok=False)
        save(out / "references.json", refs)
        save(
            out / "manifest.json",
            dict(
                revisions=m["revisions"],
                checkpoint=str(checkpoint),
                weights=m["weights"],
                diagnostic_harness=git(ROOT, "rev-parse", "HEAD"),
                runtime=str(candidate),
                source=str(args.source.resolve()),
                jobs=[j for lane in lanes for j in lane],
                argv=sys.argv,
            ),
        )
        with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
            futures = [
                executor.submit(run_lane, out, candidate, checkpoint, lane) for lane in lanes
            ]
            for f in futures:
                f.result()
    if not report(out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
