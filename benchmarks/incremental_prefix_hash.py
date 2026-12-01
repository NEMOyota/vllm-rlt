"""P1-09 paired CPU publication and W3/W4 Ascend validation against 0a5914f."""

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BASE = "0a5914f27f13e300d388f32ef229b0fb6b7bb602"
SEED = 797543261


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def npu_arm(args):
    import torch
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    from benchmarks import ascend_prefix_benefit as benefit
    from vllm_rlt.device import resolve_device
    from vllm_rlt.models import OuroForCausalLM

    dev = resolve_device("npu:0")
    torch.npu.set_device(dev)
    torch.npu.matmul.allow_hf32 = False
    count = args.sample == "counts"
    stages = {}
    raw_batch = benefit.batch_run

    def observe(engine, prompts, params, *, tag):
        cache = engine.cache_manager
        stats = defaultdict(Counter)
        active = None

        def instrument(fn, name):
            def wrapped(*a, **kw):
                nonlocal active
                if active is not None:
                    return fn(*a, **kw)
                active = name
                start = 0 if count else perf_counter_ns()
                try:
                    return fn(*a, **kw)
                finally:
                    if not count:
                        stats[name]["wall_ns"] += perf_counter_ns() - start
                    stats[name]["calls"] += 1
                    active = None

            return wrapped

        original_keys = cache._prefix_keys

        def counted_keys(*a, **kw):
            for key in original_keys(*a, **kw):
                stats[active or "lookup"]["hashes"] += 1
                yield key

        with ExitStack() as hooks:
            for name in ("publish_prefix", "publish_generated_prefix", "poll_prefixes"):
                hooks.enter_context(
                    patch.object(cache, name, instrument(getattr(cache, name), name))
                )
            if count:
                hooks.enter_context(patch.object(cache, "_prefix_keys", counted_keys))
            row = raw_batch(engine, prompts, params, tag=tag)
        stages[tag] = dict(
            publication=dict(stats),
            tokens=row["tokens"],
            hits=row["hits"],
            live_after=row["live_blocks_after"],
        )
        return row

    with torch.inference_mode(), patch.object(benefit, "batch_run", observe):
        model = OuroForCausalLM.from_pretrained(
            args.checkpoint, device=dev, dtype=torch.bfloat16
        ).eval()
        result = benefit.measure_arm(
            model, benefit.WORKLOADS[args.case], SEED, 256, True, full_warmup=True
        )
    return dict(
        result=result,
        stages=stages,
        card=torch.npu.get_device_name(0),
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
    )


def npu_compare(rows):
    a, b = (rows[k]["time"] for k in ("A", "B"))
    controls = (
        "input_sha256",
        "num_blocks",
        "prefill_rows",
        "hit_tokens",
        "hits",
        "fia_calls",
        "sdpa_prefill_calls",
        "output_tokens",
        "block_size",
        "warmup_output_length",
        "ascend_paged_prefill",
    )
    reference = a["result"]
    from benchmarks.ascend_single_fia_report import first_diff

    issues = [] if reference["fia_calls"] > 0 else ["target performed no paged FIA"]
    differences = []
    for arm, samples in rows.items():
        for sample, item in samples.items():
            issues.extend(
                f"{arm}/{sample}/{k}" for k in controls if item["result"][k] != reference[k]
            )
            issues.extend(
                f"{arm}/{sample}/{k}"
                for k in ("card", "visible", "torch", "torch_npu", "cann")
                if item[k] != a[k]
            )
            for stage, expected in a["stages"].items():
                actual = item["stages"][stage]
                if actual["live_after"] or actual["hits"] != expected["hits"]:
                    issues.append(f"{arm}/{sample}/{stage}/resources_or_hits")
                for i, (left, right) in enumerate(
                    zip(expected["tokens"], actual["tokens"], strict=True)
                ):
                    diff = first_diff(left, right)
                    if diff is not None:
                        differences.append(
                            dict(arm=arm, sample=sample, stage=stage, request=i, **diff)
                        )
    return dict(
        status="FAIL" if issues else "DIAGNOSTIC" if differences else "PASS",
        structural_issues=issues,
        output_differences=differences,
        target={
            arm: dict(
                ttft_p50_ms=s["time"]["result"]["ttft_p50_ms"],
                ttft_p95_ms=s["time"]["result"]["ttft_p95_ms"],
                output_tok_s=s["time"]["result"]["output_tok_s"],
                hits=s["time"]["result"]["hits"],
                prefill_rows=s["time"]["result"]["prefill_rows"],
                fia_calls=s["time"]["result"]["fia_calls"],
                times=s["time"]["stages"]["target"]["publication"],
                counts=s["counts"]["stages"]["target"]["publication"],
            )
            for arm, s in rows.items()
        },
        ttft_p50_saved_ms=reference["ttft_p50_ms"] - b["result"]["ttft_p50_ms"],
        throughput_change_pct=100 * (b["result"]["output_tok_s"] / reference["output_tok_s"] - 1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["cpu", "npu"])
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--cases", choices=["W3", "W4"], nargs="+", default=["W3", "W4"])
    p.add_argument("--cpu-rounds", type=int, default=3)
    p.add_argument("--case", choices=["W3", "W4"], help=argparse.SUPPRESS)
    p.add_argument("--sample", choices=["counts", "time"], help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.sample:
        # The harness comes from the candidate. All engine modules must come from the selected arm.
        sys.path.insert(0, str(Path.cwd()))
        from vllm_rlt.core import kv_cache_manager

        if Path(kv_cache_manager.__file__).resolve().parents[2] != Path.cwd():
            raise RuntimeError("wrong runtime checkout")
        if args.mode == "cpu":
            from incremental_prefix_hash_cpu import run

            obj = run(args.sample == "counts")
        else:
            obj = npu_arm(args)
        save(args.out, obj)
        return
    if not args.baseline or args.cpu_rounds < 1:
        p.error("provide --baseline at 0a5914f and a positive --cpu-rounds")
    repos = {"A": args.baseline.resolve(), "B": ROOT}
    revisions = {arm: git(path, "rev-parse", "HEAD") for arm, path in repos.items()}
    if revisions["A"] != BASE or repos["A"] == ROOT:
        p.error("arm A requires a separate 0a5914f checkout")
    for path in repos.values():
        if git(
            path, "status", "--porcelain", "--untracked-files=no", "--", "vllm_rlt", "benchmarks"
        ):
            p.error(f"uncommitted runtime or benchmark changes in {path}")
    checkpoint = None
    weights = None
    if args.mode == "npu":
        if not args.checkpoint or not args.checkpoint.is_dir():
            p.error("provide the local Ouro checkpoint directory")
        if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal():
            p.error("set ASCEND_RT_VISIBLE_DEVICES to one physical card")
        from benchmarks.ascend_prefix_resident_capacity import fingerprint

        checkpoint = args.checkpoint.resolve()
        weights = fingerprint(checkpoint)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "manifest.json",
        dict(
            revisions=revisions,
            mode=args.mode,
            python=sys.version,
            host=platform.node(),
            platform=platform.platform(),
            argv=sys.argv,
            checkpoint=str(checkpoint) if checkpoint else None,
            weights=weights,
            seed=SEED,
            block=16,
            chunk=256,
            loops=4,
            visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        ),
    )

    def worker(arm, sample, label, case=None):
        dest = out / f"{label}-{arm}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            args.mode,
            "--sample",
            sample,
            "--out",
            str(dest),
        ]
        if case:
            cmd.extend(["--case", case, "--checkpoint", str(checkpoint)])
        env = dict(os.environ, PYTHONPATH=str(repos[arm]))
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(
                cmd, cwd=repos[arm], env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        return json.loads(dest.read_text())

    if args.mode == "cpu":
        from benchmarks.incremental_prefix_hash_cpu import compare

        rows = {"A": [], "B": []}
        for i in range(args.cpu_rounds + 1):
            for arm in "BA" if i and i % 2 == 0 else "AB":
                rows[arm].append(worker(arm, "counts" if i == 0 else "time", f"cpu-{i}"))
        report = compare(rows)
    else:
        report = {}
        for case in dict.fromkeys(args.cases):
            rows = {"A": {}, "B": {}}
            try:
                for sample, order in (("time", "AB"), ("counts", "BA")):
                    for arm in order:
                        rows[arm][sample] = worker(arm, sample, f"{case}-{sample}", case)
            except subprocess.CalledProcessError as exc:
                report[case] = dict(
                    status="INCOMPLETE",
                    worker_exit_code=exc.returncode,
                    log=f"{case}-{sample}-{arm}.log",
                )
            else:
                report[case] = npu_compare(rows)
            save(out / "summary.json", report)
    save(out / "summary.json", report)
    print(out / "summary.json", {k: r["status"] for k, r in report.items()}, flush=True)
    if any(r["status"] != "PASS" for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
