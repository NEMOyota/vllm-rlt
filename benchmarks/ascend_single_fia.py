"""Single-request paged attention microbenchmark. Run from the repo with python -m."""

import argparse
import csv
import itertools
import json
import math
import os
import random
import subprocess
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from benchmarks import ascend_paged_prefill_probe as probe
from vllm_rlt.kernels.ascend_attention import AscendAttention, _flat_kv_rows

SHAPES = {
    "w1": (32, 128),
    "s1": (1, 129),
    "s8": (8, 104),
    "s16": (16, 144),
    **{f"w3-{i}": (256, 3072 + 256 * i) for i in range(1, 5)},
}
PAGES = (16, 128)
ORDERS = ("contiguous", "scattered")
METHODS = ("gather_sdpa", "fia_layer", "fia_op")
PROFILE_METHODS = METHODS[:2]


def inputs(q_len, kv_len, seed):
    gen = torch.Generator().manual_seed(seed)
    shape = (kv_len, probe.HEADS, probe.DIM)
    q = torch.randn(q_len, *shape[1:], generator=gen).bfloat16()
    k = torch.randn(shape, generator=gen).bfloat16()
    v = torch.randn(shape, generator=gen).bfloat16()
    # Bound the position signal even at KV=4096; the independent oracle sees it too.
    v[:, :, 0] = torch.arange(kv_len)[:, None] / kv_len
    # Amplify an erroneous look-ahead even when only a few future rows sit
    # behind a very long prefix. Other heads keep random BF16 values.
    q[:, 0] = 0
    q[:, 0, 0] = 8
    k[:, 0] = 0
    k[-q_len:, 0, 0] = 12
    v[:, 0, 1] = 0
    v[kv_len - q_len // 2 :, 0, 1] = 2
    return q, k.unsqueeze(0), v.unsqueeze(0)


def pack(k, v, page, order, seed):
    length = k.shape[1]
    width = math.ceil(length / page)
    capacity = 2 * math.ceil(length / 128) * 128  # identical token capacity for 16 and 128
    blocks = capacity // page
    ids = list(range(1, width + 1))
    if order == "scattered" and width > 1:
        ids = random.Random(seed + page).sample(range(1, blocks, 2), width)
    size = (blocks, page, probe.HEADS * probe.DIM)
    pk, pv = torch.full(size, 5, dtype=k.dtype), torch.full(size, -7, dtype=v.dtype)
    for i, physical in enumerate(ids):
        start = i * page
        n = min(page, length - start)
        pk[physical, :n].copy_(k[0, start : start + n].flatten(1))
        pv[physical, :n].copy_(v[0, start : start + n].flatten(1))
    return pk, pv, torch.tensor([ids], dtype=torch.int32)


class Fixture:
    def __init__(self, q, k, v, page, order, seed, device, mask, *, cpu_test=False):
        pk, pv, table = pack(k, v, page, order, seed)
        layers, layer = (3, 1) if cpu_test else (probe.LAYERS, probe.LAYER)
        self.k, self.v, self.layer = probe.make_pools(pk, pv, "rlt", device, layers, layer)
        self.q = q.to(device)
        self.q_len, self.kv_len = len(q), k.shape[1]
        self.table = table.to(device)
        self.ids = table[0].tolist()
        self.mask = mask
        self.page = page
        self.attention = AscendAttention()

    def prepare(self, method, fused):
        q, q_len, kv_len = self.q, self.q_len, self.kv_len
        if method == "gather_sdpa":
            groups = self.attention._plan(
                [0] * q_len, range(kv_len - q_len + 1, kv_len + 1), q.device, packed=True
            )

            def gather():
                k, v = self.k[:, self.layer], self.v[:, self.layer]
                return self.attention._forward(
                    q, k, v, self.table, groups, flat_rows=_flat_kv_rows(k, v)
                )

            return gather

        # Same table mapping, zero-copy KV views and sparse mask as AscendPagedPrefill.
        # The single-range/page-size dispatch guards live outside this operator probe.
        if fused is None:
            raise RuntimeError("torch_npu does not export npu_fused_infer_attention_score")
        bases = torch.where(self.table < 0, self.table[:, :1], self.table) * self.k.size(1)
        static = bases + self.layer if method == "fia_op" else None
        key = self.k.view(-1, self.page, probe.HEADS * probe.DIM)
        value = self.v.view_as(key)
        if key.data_ptr() != self.k.data_ptr() or value.data_ptr() != self.v.data_ptr():
            raise RuntimeError("FIA pool views lost storage aliasing")
        kwargs = dict(
            input_layout="TND",
            block_size=self.page,
            num_heads=probe.HEADS,
            num_key_value_heads=probe.HEADS,
            actual_seq_lengths=[q_len],
            actual_seq_lengths_kv=[kv_len],
            scale=probe.DIM**-0.5,
            inner_precise=0,
            sparse_mode=3,
            atten_mask=self.mask,
        )

        def fia():
            if static is None:
                layer_key = self.k.view(-1, self.page, probe.HEADS * probe.DIM)
                layer_value = self.v.view_as(layer_key)
                return fused(
                    q.contiguous(), layer_key, layer_value, block_table=bases + self.layer, **kwargs
                )[0]
            return fused(q.contiguous(), key, value, block_table=static, **kwargs)[0]

        return fia


def error(actual, ref):
    if actual.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16, got {actual.dtype}")
    return probe.compare(actual, ref.float(), [len(actual)])[0]


def stats(samples):
    ordered = sorted(samples)
    return dict(p50=median(ordered), p90=ordered[math.ceil(len(ordered) * 0.9) - 1])


def wall(call):
    # Start with an empty queue. Python submit time includes any internal blocking.
    torch.npu.synchronize()
    start = perf_counter_ns()
    out = call()
    submitted = perf_counter_ns()
    torch.npu.synchronize()
    done = perf_counter_ns()
    return out, (submitted - start) / 1000, (done - start) / 1000


def measure(calls, records, repeats):
    # Counterbalance configuration order on the same stream/card each round.
    keys = list(calls)
    for i in range(repeats):
        for key in keys[i % len(keys) :] + keys[: i % len(keys)]:
            row = records[key]
            if "error" in row:
                continue
            try:
                _, host, e2e = wall(calls[key])
                row["samples"].append(dict(round=i + 1, submit_us=host, e2e_us=e2e))
            except Exception as exc:
                row["error"] = str(exc)
    # Separate event-enabled samples to avoid event recording in clean host/E2E timing.
    for key, call in calls.items():
        row = records[key]
        if "error" in row:
            continue
        try:
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            for _ in range(repeats):
                start.record()
                call()
                end.record()
                end.synchronize()
                row["stream_samples_us"].append(start.elapsed_time(end) * 1000)
            row["stream_us"] = stats(row["stream_samples_us"])
            for metric in ("submit_us", "e2e_us"):
                row[metric] = stats([s[metric] for s in row["samples"]])
        except Exception as exc:
            row["error"] = str(exc)


def union_us(intervals):
    elapsed = 0.0
    cursor = -math.inf
    for a, b in sorted(intervals):
        elapsed += max(0, b - max(a, cursor))
        cursor = max(b, cursor)
    return elapsed


def timed_events(events):
    """CANN exports both JSON numbers and decimal strings for trace timestamps."""
    for e in events:
        if e.get("ph") != "X":
            continue
        ts, dur = float(e["ts"]), float(e.get("dur", 0))
        if dur > 0:
            yield dict(e, ts=ts, dur=dur)


def summarize_trace(path, labels):
    payload = json.loads(path.read_text())
    events = payload["traceEvents"] if isinstance(payload, dict) else payload
    tracks = {
        str(e["pid"]): str(e.get("args", {}).get("name", "")).lower()
        for e in events
        if e.get("ph") == "M" and e.get("name") == "process_name"
    }
    spans = list(timed_events(events))
    summary, detail = {}, []
    for label in labels:
        windows = [e for e in spans if e["name"] == label]
        if len(windows) != 1:
            raise RuntimeError(f"expected one synchronized profile window for {label}")
        lo, duration = windows[0]["ts"], windows[0]["dur"]
        intervals, api_intervals = [], []
        by_op = defaultdict(list)
        for e in spans:
            name, cat = e["name"], str(e.get("cat", "")).lower()
            a, b = max(e["ts"], lo), min(e["ts"] + e["dur"], lo + duration)
            if b <= a:
                continue
            track = tracks.get(str(e["pid"]), "")
            if "ascend hardware" in track or cat in {"kernel", "memcpy", "memset"}:
                side = "device"
                intervals.append((a, b))
            elif ("cann" in track or cat in {"runtime", "ascendcl", "node", "aclnn"}) and (
                name.lower().startswith(("aclnn", "node@launch", "aclrtlaunch", "rtkernellaunch"))
            ):
                side = "host_api"
                api_intervals.append((a, b))
            else:
                continue
            by_op[side, name].append(b - a)
        for (side, name), values in sorted(by_op.items()):
            detail.append(
                dict(window=label, side=side, name=name, count=len(values), total_us=sum(values))
            )
        fia = [
            d
            for (side, name), ds in by_op.items()
            if side == "device"
            and any(
                s in name.lower()
                for s in (
                    "fusedinferattention",
                    "increflashattention",
                    "promptflashattention",
                    "fused_infer_attention",
                )
            )
            for d in ds
        ]
        has_api = any(s == "host_api" for s, _ in by_op)
        summary[label] = dict(
            device_union_us=union_us(intervals) if intervals else None,
            host_api_union_us=union_us(api_intervals) if has_api else None,
            device_tasks=len(intervals),
            fia_kernel_us=sum(fia) if fia else None,
            fia_kernel_count=len(fia),
            has_host_api=has_api,
            status="OK"
            if intervals and has_api and ("fia_layer" not in label or fia)
            else "REVIEW_TRACE",
        )
    return summary, detail


def profile_once(npu, calls, outputs, out, case):
    labels = {key: f"p003/{case}/{key[0]}/{key[1]}/{key[2]}" for key in calls}
    if not labels:
        return {}, []
    torch.npu.synchronize()
    p = npu.profiler
    observed = {}
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1),
    ) as prof:
        for key, label in labels.items():
            with torch.profiler.record_function(label):
                observed[key] = calls[key]()
                torch.npu.synchronize()  # each bounded window contains exactly one path
    path = out / f"{case}-trace.json"
    prof.export_chrome_trace(str(path))
    summaries, ops = summarize_trace(path, labels.values())
    for key, value in observed.items():
        row = summaries[labels[key]]
        row["matches_unprofiled"] = torch.equal(value.cpu(), outputs[key])
        if not row["matches_unprofiled"]:
            row["status"] = "OUTPUT_CHANGED"
    return summaries, ops


def paired(case, records, outputs):
    pairs = []
    for key, row in records.items():
        page, order, method = key
        controls = {}
        if method.startswith("fia"):
            controls["vs_gather_same_page"] = (page, order, "gather_sdpa")
        if page == 16:
            controls["page16_vs_128"] = (128, order, method)
        if order == "scattered":
            controls["scattered_vs_contiguous"] = (page, "contiguous", method)
        for kind, other in controls.items():
            if other not in records:
                continue
            r = dict(
                case=case,
                page=page,
                order=order,
                method=method,
                comparison=kind,
                control_page=other[0],
                control_order=other[1],
                control_method=other[2],
                status="INCOMPLETE",
            )
            ctrl = records[other]
            if key in outputs and other in outputs:
                err = error(outputs[key], outputs[other])
                r.update(max_abs=err["max_abs"], rms=err["rms"], bad_elements=err["bad_elements"])
                if (
                    any(rec["numeric"]["bad_elements"] for rec in (row, ctrl))
                    or err["bad_elements"]
                ):
                    r["status"] = "NUMERIC_FAIL"
                elif "error" not in row and "error" not in ctrl:
                    r["status"] = "PASS"
                    if "e2e_us" in row and "e2e_us" in ctrl:
                        ratios = [
                            b["e2e_us"] / a["e2e_us"]
                            for a, b in zip(row["samples"], ctrl["samples"], strict=True)
                        ]
                        r["paired_e2e_speedup"] = median(ratios)
                        r["faster_rounds"] = sum(x > 1 for x in ratios)
                        r["rounds"] = len(ratios)
            pairs.append(r)
    return pairs


def run_case(args, case, npu, mask):
    q_len, kv_len = SHAPES[case]
    q, k, v = inputs(q_len, kv_len, args.seed)
    expected = probe.reference(q, k, v, [q_len])
    logical_hash = probe.digest(q, k, v)
    timing = args.action == "bench"
    records, calls, outputs = {}, {}, {}
    orders = ORDERS if timing else ("scattered",)
    methods = METHODS if timing else PROFILE_METHODS
    for page, order in itertools.product(PAGES, orders):
        fx = Fixture(q, k, v, page, order, args.seed, "npu:0", mask)
        for method in methods:
            key = (page, order, method)
            row = records[key] = dict(
                case=case,
                page=page,
                order=order,
                method=method,
                q=q_len,
                kv=kv_len,
                logical_sha256=logical_hash,
                page_ids=fx.ids,
                pool_shape=list(fx.k.shape),
                pool_stride=list(fx.k.stride()),
                layer=fx.layer,
                multi_page=len(fx.ids) > 1,
                samples=[],
                stream_samples_us=[],
            )
            try:
                prepare = partial(
                    fx.prepare, method, getattr(npu, "npu_fused_infer_attention_score", None)
                )

                call = prepare()
                for _ in range(args.warmup):
                    call()
                torch.npu.synchronize()
                if timing:
                    meta = [wall(prepare)[1:] for _ in range(5)]
                    row["meta_submit_us"] = median(x for x, _ in meta)
                    row["meta_ready_us"] = median(y for _, y in meta)
                actual = call().cpu()
                row["numeric"] = error(actual, expected)
                row["output_sha256"] = probe.digest(actual)
                outputs[key] = actual
                calls[key] = call
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    profiles, ops = {}, []
    profile_error = None
    if timing and calls:
        measure(calls, records, args.repeats)
    elif not timing:
        try:
            profiles, ops = profile_once(npu, calls, outputs, args.out, case)
        except Exception as exc:
            profile_error = f"{type(exc).__name__}: {exc}"
    pairs = paired(case, records, outputs)
    valid = all("error" not in r and r["numeric"]["bad_elements"] == 0 for r in records.values())
    valid &= all(r["status"] == "PASS" for r in pairs)
    valid &= timing or (
        len(profiles) == len(records) and all(v["status"] == "OK" for v in profiles.values())
    )
    return dict(
        status="PASS" if valid else "CHECK",
        records=list(records.values()),
        pairs=pairs,
        profiles=profiles,
        profile_error=profile_error,
        ops=ops,
    )


def self_test(seed, out):
    rows = []
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
    for case, (ql, kl) in SHAPES.items():
        q, k, v = inputs(ql, kl, seed)
        expected = probe.reference(q, k, v, [ql])
        if ql > 1:
            # A right-aligned single-row query sees the entire context. Giving
            # it Q[0] simulates the incorrect unmasked first row of a suffix.
            unmasked_first = probe.reference(q[:1], k, v, [1])
            assert abs(float(unmasked_first[0, 0, 1] - expected[0, 0, 1])) > 0.1
        for page, order in itertools.product(PAGES, ORDERS):
            fx = Fixture(q, k, v, page, order, seed, "cpu", mask, cpu_test=True)
            gather = fx.prepare("gather_sdpa", None)()
            residual = error(gather, expected)
            assert residual["bad_elements"] == 0, (case, page, order)
            key, value, ids = probe.operator_inputs(fx.k, fx.v, fx.table, fx.layer)

            def cpu_fused(query, keys, values, **kw):
                assert keys.data_ptr() == key.data_ptr() and values.data_ptr() == value.data_ptr()
                assert torch.equal(kw["block_table"], ids)
                assert kw["actual_seq_lengths"] == [ql] and kw["actual_seq_lengths_kv"] == [kl]
                assert kw["block_size"] == page and kw["atten_mask"] is mask
                assert kw["input_layout"] == "TND" and kw["sparse_mode"] == 3
                assert kw["inner_precise"] == 0 and kw["scale"] == probe.DIM**-0.5
                return (probe.cpu_readback(query, keys, values, kw["block_table"], [ql], kl),)

            for method in ("fia_op", "fia_layer"):
                replay = fx.prepare(method, cpu_fused)()
                torch.testing.assert_close(replay, expected, atol=3e-5, rtol=3e-5)
            rows.append(dict(case=case, page=page, order=order, **residual))
            if len(fx.ids) > 1 and order == "scattered":
                assert min(b - a for a, b in itertools.pairwise(sorted(fx.ids))) >= 2
            assert fx.k.shape[0] * page == 2 * math.ceil(kl / 128) * 128
    if out:
        out.mkdir(parents=True, exist_ok=False)
        probe.write_json(
            out / "self-test.json",
            dict(status="PASS", device="CPU", seed=seed, device_fia_executed=False, fixtures=rows),
        )
    print(f"PASS: {len(rows)} CPU fixtures; real Gather+SDPA and both FIA argument mappings")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def reparse(source, out, cases):
    windows, ops = [], []
    for case in cases:
        labels = [
            f"p003/{case}/{page}/scattered/{method}" for page in PAGES for method in PROFILE_METHODS
        ]
        summaries, details = summarize_trace(source / f"{case}-trace.json", labels)
        windows.extend(dict(window=k, **v) for k, v in summaries.items())
        ops.extend(details)
    write_csv(out / "profile_windows.csv", windows)
    write_csv(out / "profile_ops.csv", ops)
    status = "OK" if all(w["status"] == "OK" for w in windows) else "REVIEW_TRACE"
    probe.write_json(
        out / "summary.json",
        dict(status=status, cases=cases, source=str(source.resolve()), matches_unprofiled=None),
    )
    return int(status != "OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["self-test", "bench", "profile", "reparse"])
    p.add_argument("--out", type=Path, help="new output directory (optional for self-test)")
    p.add_argument("--cases", nargs="+", choices=SHAPES, help="default: all; profile: w1 w3-4")
    p.add_argument("--trace-dir", type=Path, help="existing profile directory for reparse")
    p.add_argument("--seed", type=int, default=797543261)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=24, help="clean timing samples per path")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "self-test":
        self_test(args.seed, args.out)
        return 0
    if not args.out or args.warmup < 1 or args.repeats < 1:
        p.error("--out and positive warmup/repeats are required")
    cases = args.cases or (
        ["w1", "w3-4"] if args.action in ("profile", "reparse") else list(SHAPES)
    )
    if len(set(cases)) != len(cases):
        p.error("duplicate case names")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "reparse":
        if not args.trace_dir:
            p.error("reparse requires --trace-dir")
        return reparse(args.trace_dir, args.out, cases)
    import torch_npu

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    env = probe.environment()
    env.update(
        torch_npu=str(torch_npu.__version__),
        device_name=torch.npu.get_device_name(0),
        allow_hf32=bool(torch.npu.matmul.allow_hf32),
        task_queue_enable=os.environ.get("TASK_QUEUE_ENABLE"),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        git=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True
        ).strip(),
    )
    # The production compressed mask is cached per stream. Exclude this one-off from hot calls.
    mask, mask_submit, mask_ready = wall(
        lambda: torch.ones(2048, 2048, dtype=torch.bool).triu_(1).to("npu:0")
    )
    summary = dict(
        action=args.action,
        cases=cases,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats if args.action == "bench" else 1,
        environment=env,
        atol=probe.ATOL,
        rtol=probe.RTOL,
        mask_init_submit_us=mask_submit,
        mask_init_ready_us=mask_ready,
        results={},
    )
    if args.action == "bench":
        summary["empty_call_e2e_us"] = stats([wall(lambda: None)[2] for _ in range(24)])
    rows, pairs, ops, windows = [], [], [], []
    for case in cases:
        try:
            result = run_case(args, case, torch_npu, mask)
        except Exception as exc:
            result = dict(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        probe.write_json(args.out / f"{case}.json", result)
        summary["results"][case] = result["status"]
        for r in result.get("records", []):
            fields = {
                k: v
                for k, v in r.items()
                if k
                not in {
                    "samples",
                    "stream_samples_us",
                    "page_ids",
                    "numeric",
                    "submit_us",
                    "e2e_us",
                    "stream_us",
                }
            }
            fields.update(r.get("numeric", {}))
            for metric in ("submit_us", "e2e_us", "stream_us"):
                for percentile, time in r.get(metric, {}).items():
                    fields[f"{metric}_{percentile}"] = time
            rows.append(fields)
        pairs.extend(result.get("pairs", []))
        ops.extend(result.get("ops", []))
        windows.extend(dict(window=k, **v) for k, v in result.get("profiles", {}).items())
        print(case, result["status"], result.get("error", ""), flush=True)
    write_csv(args.out / "records.csv", rows)
    write_csv(args.out / "pairs.csv", pairs)
    if args.action == "profile":
        write_csv(args.out / "profile_ops.csv", ops)
        write_csv(args.out / "profile_windows.csv", windows)
    summary["status"] = "PASS" if all(v == "PASS" for v in summary["results"].values()) else "CHECK"
    probe.write_json(args.out / "summary.json", summary)
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    with torch.inference_mode():
        raise SystemExit(main())
