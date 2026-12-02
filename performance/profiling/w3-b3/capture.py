"""One W3 target per process. Warmup and primer use the frozen Phase 2 harness."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


CAPTURE_WINDOWS = {"ops-only": "request", "full": "short"}


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def placement(card, cpus):
    if not card.isascii() or not card.isdecimal() or str(int(card)) != card:
        raise ValueError(f"Expected one physical NPU ID, got {card!r}")
    effective = subprocess.check_output(
        [
            "taskset",
            "-c",
            cpus,
            sys.executable,
            "-c",
            "import os,json;print(json.dumps(sorted(os.sched_getaffinity(0))))",
        ],
        text=True,
    )
    return dict(card=card, cpu_list=cpus, affinity=json.loads(effective))


def preflight(model, out, repo, ops_card, ops_cpus, full_card, full_cpus):
    ops = placement(ops_card, ops_cpus)
    full = placement(full_card, full_cpus)
    if (ops["card"], ops["affinity"]) != ("2", list(range(48, 72))) or (
        full["card"],
        full["affinity"],
    ) != ("3", list(range(72, 96))):
        raise ValueError("W3 requires NPU 2 / CPUs 48–71 and NPU 3 / CPUs 72–95.")
    weights = json.loads((repo / "manifests/910B3.json").read_text())["weights"]
    if any(digest(model / name) != expected for name, expected in weights.items()):
        raise RuntimeError("Checkpoint fingerprint differs from Phase 2.")
    plan = dict(
        weights=weights,
        tools_sha=git(repo, "rev-parse", "HEAD"),
        layout="parallel",
        capture_windows=CAPTURE_WINDOWS,
        placements={"ops-only": ops, "full": full},
        seed=797543261,
    )
    path = out / "private/plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError("Run identity changed. Use a new output directory.")
    save(path, plan)


def collect(model_dir, out, repo, runtime, harness, dest, arm, mode, window):
    if arm not in ("A", "D") or CAPTURE_WINDOWS.get(mode) != window:
        raise ValueError("Unexpected arm or capture window for the four-target W3 plan")
    sys.path.insert(0, str(runtime))
    import vllm_rlt

    if Path(vllm_rlt.__file__).resolve().parents[1] != runtime:
        raise RuntimeError("Imported a different runtime")
    sys.path.insert(0, str(harness))
    import torch
    import torch_npu
    from torch_npu import profiler as prof
    from torch_npu.utils.collect_env import get_cann_version
    from benchmarks.ascend_phase2 import workload as w
    from vllm_rlt.kernels import ascend_attention
    from vllm_rlt.models import OuroForCausalLM

    if Path(w.__file__).resolve().parents[2] != harness:
        raise RuntimeError("Imported a different workload generator")
    expected = json.loads((repo / f"records/910B3/W3-r1-{arm}.json").read_text())
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    identity = dict(
        chip=torch.npu.get_device_name(0),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        hf32=bool(torch.npu.matmul.allow_hf32),
    )
    if torch.npu.device_count() != 1 or any(
        v != expected["identity"][k] for k, v in identity.items()
    ):
        raise RuntimeError(
            f"Device/software mismatch with frozen 910B3 fixture: {identity}"
        )
    identity.update(
        card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        local=0,
        affinity=sorted(os.sched_getaffinity(0)),
        python=platform.python_version(),
        runtime=git(runtime, "rev-parse", "HEAD"),
        harness=git(harness, "rev-parse", "HEAD"),
    )
    plan = json.loads((out / "private/plan.json").read_text())
    assigned = plan["placements"][mode]
    if any(identity[k] != assigned[k] for k in ("card", "affinity")):
        raise RuntimeError("Worker does not match its assigned NPU and CPU set")
    config = dict(
        activities=["CPU", "NPU"],
        record_shapes=mode == "full",
        profile_memory=mode == "full",
        with_stack=mode == "full",
        with_flops=False,
        level="Level1",
        data_simplification=False,
    )
    info = dict(
        arm=arm,
        mode=mode,
        window=window,
        identity=identity,
        profiler=config,
        plan=plan,
    )
    save(dest / "config.json", info)
    raw = dest / "raw"
    raw.mkdir()
    with torch.inference_mode():
        model = OuroForCausalLM.from_pretrained(
            model_dir, device="npu:0", dtype=torch.bfloat16
        ).eval()
        fixture = w.WORKLOADS["W3"]
        e = w.engine(model, arm, w.pool(fixture), fixture.clients, w.BUDGET["W3"])
        try:
            warm, wt, _ = w.workload_inputs(fixture, ~w.SEED, model.config.vocab_size)
            donor, targets, _ = w.workload_inputs(
                fixture, w.SEED, model.config.vocab_size
            )
            ref = expected["data"]
            if w.digest(targets) != ref["input_sha"] or len(targets) != 1:
                raise RuntimeError("W3 target identity mismatch")
            if model.config.num_hidden_layers != 24 or model.config.total_ut_steps != 4:
                raise RuntimeError("Unexpected model geometry")
            info["inputs"] = dict(
                target_sha=w.digest(targets),
                donor_sha=w.digest(donor),
                primer_sha=w.digest(donor[:3072]) if arm == "D" else None,
            )
            info["execution"] = asdict(e.execution_config)
            info["scheduler"] = asdict(e.scheduler.config)
            if (
                info["execution"] != ref["config"]["execution"]
                or info["scheduler"] != ref["config"]["scheduler"]
            ):
                raise RuntimeError(
                    "Execution/scheduler config differs from archived W3"
                )
            w.cohort(e, [warm], 1, "warm-donor")
            w.cohort(e, wt[: fixture.residents], 128, "warm")
            w.check_drained(e, clear=True)
            if arm == "D" and w.cohort(e, [donor[:3072]], 1, "primer")["hits"] != [0]:
                raise RuntimeError("Primer unexpectedly hit")
            params = w.sample(128)
            info["sampling"] = asdict(params)
            session = prof.profile(
                activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                record_shapes=config["record_shapes"],
                profile_memory=config["profile_memory"],
                with_stack=config["with_stack"],
                with_flops=False,
                experimental_config=prof._ExperimentalConfig(
                    profiler_level=prof.ProfilerLevel.Level1, data_simplification=False
                ),
                on_trace_ready=prof.tensorboard_trace_handler(
                    str(raw), analyse_flag=False
                ),
            )
            record = torch.profiler.record_function
            kernel = ascend_attention._attend
            submit = e.executor.submit
            sdpa = 0

            def counted(*args, **kwargs):
                nonlocal sdpa
                sdpa += 1
                return kernel(*args, **kwargs)

            def marked(batch, *args, **kwargs):
                if active:
                    with record("w3.submit." + batch.phase.value):
                        return submit(batch, *args, **kwargs)
                return submit(batch, *args, **kwargs)

            c = e.cache_manager
            paged = getattr(c.attention, "packed_pool_prefill", None)
            initial_calls = getattr(paged, "calls", 0)
            initial_hits = c.prefix_hits
            spans = []
            profiled_spans = []
            tokens_at_window_end = None
            ids = []
            result = None
            active = False
            captured = False
            hit = 0 if arm == "A" else 3072
            e.model_runner.synchronize()
            torch.npu.reset_peak_memory_stats()
            with ExitStack() as patches, ExitStack() as scope:
                patches.enter_context(
                    patch.object(ascend_attention, "_attend", counted)
                )
                patches.enter_context(patch.object(e.executor, "submit", marked))

                def start():
                    nonlocal active, captured
                    scope.enter_context(session)
                    scope.enter_context(record("w3.roi." + window))
                    active = captured = True

                if window == "request":
                    start()
                e.add_request("target-0", targets[0], params)
                end_pos = hit
                while e.has_unfinished_requests():
                    if window == "short" and not captured and end_pos == 3840:
                        e.model_runner.synchronize()
                        start()
                    outputs = e.step()
                    sched = e.last_schedule
                    if sched and sched.phase.value == "prefill":
                        for item in sched.requests:
                            spans.append([item.token_start, item.token_count])
                            if active:
                                profiled_spans.append(spans[-1])
                            end_pos = item.token_start + item.token_count
                    for response in outputs:
                        new_ids = response.token_ids
                        if active:
                            for n in (1, 2, 128):
                                if len(ids) < n <= len(new_ids):
                                    with record(f"w3.token.{n:03d}"):
                                        pass
                        ids = list(new_ids)
                        if response.finished:
                            result = dict(
                                ids=ids,
                                depths=list(response.exit_depths),
                                finish=response.finish_reason,
                            )
                    if active and window == "short" and len(ids) >= 2:
                        with record("w3.drain.short"):
                            e.model_runner.synchronize()
                        tokens_at_window_end = len(ids)
                        scope.close()
                        active = False
                if active:
                    tokens_at_window_end = len(ids)
                    with record("w3.drain.request"):
                        e.model_runner.synchronize()
                else:
                    e.model_runner.synchronize()
            drain = w.check_drained(e)
            rows = sum(n for _, n in spans)
            fia = getattr(paged, "calls", 0) - initial_calls
            matched = result == ref["outputs"][0]
            info.update(
                actual_output=result,
                matches_phase2=matched,
                spans=spans,
                profiled_spans=profiled_spans,
                tokens_at_window_end=tokens_at_window_end,
                rows=rows,
                hits=c.prefix_hits - initial_hits,
                sdpa=sdpa,
                fia=fia,
                drain=drain,
                peak_allocated_bytes=torch.npu.max_memory_allocated(),
                pool_blocks=c.num_blocks,
                pool_bytes=c.bytes_per_block * c.num_blocks,
            )
            audit = json.loads(
                (repo / f"records/910B3/W3-audit-{arm}.json").read_text()
            )["data"]
            ok = (
                captured
                and matched
                and tokens_at_window_end == (128 if window == "request" else 2)
                and profiled_spans == (spans if window == "request" else [[3840, 256]])
                and spans == ref["spans"]["target-0"]
                and info["hits"] == hit
                and rows == 4096 - hit
                and fia == audit["fia"]
                and sdpa == audit["sdpa"]
                and c.num_blocks == 2112
                and drain["live_requests"] == drain["pending_publications"] == 0
            )
            info["verdict"] = "MATCH" if ok else "DIAGNOSTIC"
            save(dest / "request.json", info)
            public = out / "public" / dest.name
            public.mkdir(exist_ok=True)
            save(public / "request.json", public_request(info))
            if not ok:
                raise RuntimeError(
                    "Profiled request differs from W3 control. See request.json."
                )
        finally:
            e.close()


def public_request(run):
    """Keep generation evidence verifiable while the full sequence stays on the server."""
    record = dict(run)
    output = record.pop("actual_output")
    record["output_check"] = None
    if output is not None:
        record["output_check"] = {
            "tokens": len(output["ids"]),
            "exit_depths": len(output["depths"]),
            "all_depth_four": all(depth == 4 for depth in output["depths"]),
            "finish": output["finish"],
            "ids_and_depths_sha256": hashlib.sha256(
                json.dumps(
                    [output["ids"], output["depths"]], separators=(",", ":")
                ).encode()
            ).hexdigest(),
        }
    return record


def export(dest):
    if json.loads((dest / "request.json").read_text())["verdict"] != "MATCH":
        raise RuntimeError("DIAGNOSTIC request; inspect before exporting")
    raw = dest / "raw"
    traces = list(raw.rglob("trace_view.json"))
    if not traces:
        from torch_npu.profiler.profiler import analyse

        analyse(str(raw.resolve()), max_process_number=1)
        traces = list(raw.rglob("trace_view.json"))
    if len(traces) != 1 or traces[0].stat().st_size == 0:
        raise RuntimeError("Missing or ambiguous trace_view.json")
    save(
        dest / "trace.json.index",
        {
            "relative": str(traces[0].relative_to(dest)),
            "bytes": traces[0].stat().st_size,
            "sha256": digest(traces[0]),
        },
    )
    print(dest.name, traces[0].stat().st_size, "trace bytes", flush=True)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "preflight":
        preflight(*map(Path, args[:3]), *args[3:])
    elif cmd == "collect":
        collect(*map(Path, args[:6]), *args[6:])
    elif cmd == "export":
        export(Path(args[0]))
    else:
        raise SystemExit("Use run.sh")
