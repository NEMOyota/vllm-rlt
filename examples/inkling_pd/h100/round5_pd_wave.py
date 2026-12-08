"""Focused hardware diagnostic for RLT's P/D boundary. Does not qualify native parity."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import run  # initializes the historical bench module path
import torch
from safetensors import safe_open

# isort: split
from bench import generate
from check import rpc, wait_for_idle
from qualification import audit_lifecycle, preflight, services
from qualification_cases import entries
from round5_replay import compare_replay, verify_seal


def count_read_segments(ordered, geometry):
    """NIXL 1.5.2 make_prepped_xfer, TP1 with one strided run per region."""
    previous = None
    segments = total = 0
    for pair in ordered:
        src, dst = pair
        src_region, dst_region, length, src_stride, dst_stride = geometry[pair]
        dense = src_stride == dst_stride == length
        if previous != (src - 1, dst - 1, src_region, dst_region, length, True) or not dense:
            segments += 1
        previous = (src, dst, src_region, dst_region, length, dense)
        total += length
    return segments, total


def compare_pair(folder, row, ticket):
    inputs = [folder / f"round5-{role}" / f"request-{row}" for role in ("prefill", "decode")]
    source, dest = [json.loads((p / "map.json").read_text()) for p in inputs]
    if any(
        m["role"] != role or m["row"]["request"] != row
        for m, role in zip((source, dest), ("prefill", "decode"), strict=True)
    ):
        raise ValueError("snapshot belongs to the wrong role or target row")
    records = entries(folder)
    selected = [e for e in records if e["event"] == "request" and e.get("ticket") == ticket]
    endpoints = {(m["role"], m["row"]["rid"]) for m in (source, dest)}
    if len(selected) != 2 or {(e["role"], e["rid"]) for e in selected} != endpoints:
        raise ValueError("ticket and captured state refer to different requests")
    plan = json.loads((folder / "round5-decode" / f"read-plan-{row}.json").read_bytes())
    receipt = json.loads((folder / f"receipt-{row}.json").read_bytes())["transfer"]
    if (
        plan["rid"] != dest["row"]["rid"]
        or plan["producer"] != source["row"]["rid"]
        or plan["producer"] != receipt["remote_request_id"]
        or plan["engine"] != receipt["remote_engine_id"]
        or plan["generation"] != receipt["remote_registration_generation"]
        or plan["remote"] != receipt["remote_block_ids"]
    ):
        raise ValueError("native transfer plan differs from producer receipt")
    events = [e for e in records if e["role"] == "decode" and e.get("rid") == dest["row"]["rid"]]
    if not any(e["event"] == "finished_recving" and e["ns"] <= dest["ns"] for e in events):
        raise ValueError("no completed receive before first decode")
    pairs = Counter()
    geometry = {}
    bytes_expected = 0
    mismatches = {}
    with (
        safe_open(inputs[0] / "state.safetensors", framework="pt") as a,
        safe_open(inputs[1] / "state.safetensors", framework="pt") as b,
    ):
        names = set(a.keys())
        if len(names) != 96 or any(
            names != set(keys) for keys in (b.keys(), source["layout"], dest["layout"])
        ):
            raise ValueError("incomplete cache owners")
        for name in sorted(names):
            x, y = a.get_tensor(name), b.get_tensor(name)
            m, n = source["layout"][name], dest["layout"][name]
            if any(
                m[k] != n[k]
                for k in ("first", "end", "ranges", "group", "page_bytes", "block_size")
            ):
                raise ValueError("incompatible logical extent or owner")
            if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != x.dtype:
                raise ValueError("incompatible cache tensors")
            group = m["transfer_group"]
            if group != n["transfer_group"]:
                raise ValueError("native transfer groups differ")
            local = plan["local"][group]
            remote = plan["remote"][group][-len(local) :]
            if not local or len(remote) != len(local):
                raise ValueError("invalid native transfer length")
            mapped = []
            for info, blocks in ((m, remote), (n, local)):
                if any(not 0 < b < info["region_blocks"] for b in blocks):
                    raise ValueError("physical block outside native descriptor region")
                ids = [info["region_start"] + b for b in blocks]
                if ids[-len(info["descriptors"]) :] != info["descriptors"]:
                    raise ValueError("descriptor tail does not match actual live state")
                mapped.append(ids)
            if any(info.get("block_stride_bytes", 0) < info["page_bytes"] for info in (m, n)):
                raise ValueError(
                    "missing or invalid physical block stride for segment verification"
                )
            for pair in zip(*mapped, strict=True):
                pairs[pair] += 1
                geometry[pair] = (
                    m["region_start"],
                    n["region_start"],
                    m["page_bytes"],
                    m["block_stride_bytes"],
                    n["block_stride_bytes"],
                )
            bytes_expected += m["page_bytes"] * len(local)
            count = int((x.view(torch.int16) != y.view(torch.int16)).sum())
            if count:
                mismatches[name] = count
    observed = Counter()
    handles = {}
    for event in events:
        if event["event"] == "handle":
            if event["producer"] != source["row"]["rid"] or event["transfer"] in handles:
                raise ValueError("ambiguous source/handle")
            ordered = list(zip(event["remote"], event["local"], strict=True))
            handles[event["transfer"]] = ordered
            observed.update(ordered)
    if not handles or pairs != observed or any(v != 1 for v in pairs.values()):
        raise ValueError("actual READ differs from physical descriptor map")
    total = 0
    desc_count = 0
    for transfer, ordered in handles.items():
        part = [e for e in events if e.get("transfer") == transfer]
        (submit,) = [e for e in part if e["event"] == "submit"]
        (done,) = [e for e in part if e["event"] == "state" and e["state"] == "DONE"]
        (stats,) = [e for e in part if e["event"] == "telemetry"]
        if not source["ns"] <= submit["ns"] <= done["ns"] <= dest["ns"] or stats["bytes"] <= 0:
            raise ValueError("READ outside valid interval")
        segments, size = count_read_segments(ordered, geometry)
        if (stats["count"], stats["bytes"]) != (segments, size):
            raise ValueError(
                "native per-handle segment count or byte count disagrees with mapped pages"
            )
        total += stats["bytes"]
        desc_count += stats["count"]
    if total != bytes_expected:
        raise ValueError("native telemetry disagrees with mapped pages")
    return dict(
        row=row,
        ticket=ticket,
        logical_states=96,
        word_mismatches=mismatches,
        transfers=sorted(handles),
        registration_generation=plan["generation"],
        bytes=total,
        descriptor_count=desc_count,
        submitted_descriptor_pairs=sum(pairs.values()),
    )


def execute(out, port, colocated=False, fixed=False, replay_from=None):
    if replay_from is not None:
        verify_seal(replay_from)
        base = json.loads((replay_from / "wave-config.json").read_bytes())
        if not fixed or not base["fixed_history"] or base["colocated"] != colocated:
            raise ValueError("replay requires a frozen capture of the same RLT arm")
    runtime = preflight()
    out.mkdir(parents=True, exist_ok=False)

    def put(name, data):
        (out / name).write_text(json.dumps(data, indent=2) + "\n")

    put(
        "identity.json",
        dict(
            runtime=runtime,
            tool_commit=subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
            ).strip(),
            audit=True,
            physical_probe=True,
            full_model_files_verified_by_preflight=True,
        ),
    )
    history_file = Path(__file__).parent / "results/round5-design/history.json"
    history = json.loads(history_file.read_bytes())
    prompts = history["prompts"]
    histories = [r["reference"] for r in history["round4_natural"]["8"]] if fixed else None
    put(
        "wave-config.json",
        dict(
            colocated=colocated,
            fixed_history=fixed,
            replay_from=str(replay_from) if replay_from is not None else None,
            design_sha256=sha256(history_file.read_bytes()).hexdigest(),
        ),
    )

    put("prompts.json", prompts)
    original = run.launch

    # Change the worker extension only for these disposable services. Save actual launch argv.
    def instrument(stack, argv, log, env):
        if "--worker-extension-cls" in argv:
            i = argv.index("--worker-extension-cls") + 1
            if argv[i] != "witness.Observer":
                raise ValueError("unexpected worker extension")
            argv = list(argv)
            argv[i] = "round5_handoff_probe.Round5HandoffObserver"
            if fixed:
                argv[argv.index("--scheduler-cls") + 1] = (
                    "round5_wave_schedule.FixedColocated"
                    if colocated
                    else "round5_wave_schedule.FixedPD"
                )
            put(f"{env['RLT_PD_ROLE']}-effective-argv.json", argv)
        env = dict(env, RLT_PD_COLOCATED_CONTROL=str(int(colocated)))
        if replay_from is not None:
            env["ROUND5_REPLAY_FROM"] = str(replay_from.resolve())
        else:
            env.pop("ROUND5_REPLAY_FROM", None)
        return original(stack, argv, log, env)

    sessions = SimpleNamespace(port=port, diag_bytes=8 << 30, fixed_bytes=8 << 30)
    with (
        patch.object(run, "launch", instrument),
        services("A" if colocated else "D", out, sessions, "history") as (p, d, root),
    ):
        endpoints = [p] if colocated else [p, d]
        for url in endpoints:
            rpc(url, True, 128, histories, method="round5_handoff")
        barrier = Barrier(8, timeout=60)

        def one(i):
            ticket = uuid4().hex
            lease = root / ticket
            lease.mkdir(mode=0o700)
            tokens = []
            try:
                extra = {"rlt_pd_ticket": ticket}
                tag = f"round5-qualhist{i}end"
                barrier.wait()
                if colocated:
                    generate(p, prompts[i], 32, None, [], tokens, request_id=tag)
                    if len(tokens) != 32:
                        raise ValueError("incomplete colocated output")
                    return dict(row=i, ticket=None, tokens=tokens)
                generate(p, prompts[i], 1, extra, [], tokens, request_id=tag)
                if len(tokens) != 1:
                    raise ValueError("producer did not sample one token")
                (receipt,) = lease.glob("sample-*")
                shutil.copyfile(receipt, out / f"receipt-{i}.json")
                generate(d, prompts[i] + tokens[:1], 31, extra, [], tokens, request_id=tag)
                if len(tokens) != 32:
                    raise ValueError("incomplete output")
                return dict(row=i, ticket=ticket, tokens=tokens)
            finally:
                shutil.rmtree(lease)

        with ThreadPoolExecutor(8) as pool:
            wave = list(pool.map(one, range(8)))
        put("responses.json", wave)
        if histories is not None and [r["tokens"] for r in wave] != histories:
            raise ValueError("HTTP fixed history mismatch")
        wait_for_idle(endpoints)
        for url in endpoints:
            rpc(url, False, method="round5_handoff")
    if not colocated:
        audit_lifecycle(entries(out))
        checks = [compare_pair(out, i, wave[i]["ticket"]) for i in (1, 4)]
        put("handoff.json", checks)
        if any(c["word_mismatches"] for c in checks):
            raise ValueError("P/D handoff state differs")
    if replay_from is not None:
        report = compare_replay(
            replay_from, out, ("prefill",) if colocated else ("prefill", "decode")
        )
        put("self-replay.json", report)
        if report["status"] != "RLT_INPUTS_REPEAT":
            raise ValueError("RLT physical replay differed; see self-replay.json")
    hashes = {}
    for path in out.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[str(path.relative_to(out))] = file_digest(stream, "sha256").hexdigest()
    put("checksums.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=19780)
    parser.add_argument("--colocated", action="store_true")
    parser.add_argument("--fixed-history", action="store_true")
    parser.add_argument("--replay-from", type=Path)
    args = parser.parse_args()
    execute(args.out.resolve(), args.port, args.colocated, args.fixed_history, args.replay_from)
