"""Hardware-only diagnostic requests; imported only by the qualification tool."""

import json
import re
import shutil
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qualification_cases import Unobserved, entries, read


def startup(p, d, root, out):
    from bench import run_one
    from check import rpc, wait_for_idle

    registrations = []
    for url in (p, d):
        (reg,) = rpc(url, method="registered_regions")
        if reg["host_staging"] or reg["views"] != 96 or len(reg["group_regions"]) != 12:
            raise Unobserved("unexpected real device registration")
        registrations.append(reg)
        if reg["region_count"] != 8:
            raise Unobserved("unexpected region count")
        (out / ("registered-" + ("prefill" if url == p else "decode") + ".json")).write_text(
            json.dumps(reg)
        )
    if registrations[0] != registrations[1]:
        raise AssertionError("P/D group or region mapping differs")

    def counters(label):
        raw = subprocess.check_output(["nvidia-smi", "nvlink", "-gt", "d"], text=True)
        (out / f"nvlink-{label}.txt").write_text(raw)
        return {
            direction: [
                int(v.replace(",", ""))
                for v in re.findall(rf"\b{direction}[^:\n]*:\s*([\d,]+)", raw, re.I)
            ]
            for direction in ("Tx", "Rx")
        }

    prompt = list(range(100, 132))
    expected = run_one(p, d, root, "single", prompt, 2, 0)["tokens"]
    before = counters("before")
    result = run_one(p, d, root, "pd", prompt, 2, 0, backend="nixl", tp=1)
    wait_for_idle([p, d])
    after = counters("after")
    if expected != result["tokens"]:
        raise AssertionError("startup handoff token mismatch")
    rows = entries(out)
    related = [e for e in rows if e["event"] == "request" and e.get("ticket") == result["ticket"]]
    dest = {r["rid"] for r in related if r["role"] == "decode"}
    events = [r for r in rows if r.get("rid") in dest]
    reads = [r for r in events if r["event"] == "telemetry" and r["bytes"] > 0 and r["count"] > 0]
    done = {r["transfer"] for r in events if r.get("state") == "DONE"}
    submits = {r["transfer"] for r in events if r["event"] == "submit"}
    if (
        {r["role"] for r in related} != {"prefill", "decode"}
        or len(related) != 2
        or not reads
        or any(r["transfer"] not in done & submits for r in reads)
    ):
        raise Unobserved("startup missing scheduler, worker or native READ evidence")
    deltas = {
        direction: [b - a for a, b in zip(before[direction], after[direction], strict=True)]
        for direction in before
    }
    evidence = dict(
        ticket=result["ticket"], tokens=result["tokens"], reads=reads, nvlink_delta=deltas
    )
    (out / "startup-read.json").write_text(json.dumps(evidence, indent=2))


def verify_startup_route(out):
    """Read logs after subprocess teardown and flush; keep evidence for blocked routes."""
    evidence = read(out / "startup-read.json")
    lanes = []
    lines = (out / "decode.log").read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if "cuda_ipc/" not in line or not re.search(r"\d+\s*%|\|", line):
            continue
        header = []
        for prev in reversed(lines[max(0, i - 12) : i + 1]):
            header.append(prev)
            if re.search(
                r"remote memory (read|write)|rma[_ ]?(get|put)|active message|tagged (send|receive)",
                prev,
                re.I,
            ):
                break
        block = "\n".join(reversed(header))
        if re.search(r"rma[_ ]?get|remote memory read", block, re.I) and re.search(
            r"\bcuda(?:/[^\s|]+)?\b[^\n]*\bcuda\b", block, re.I
        ):
            lanes.append(block)
    evidence["ucx_get_lanes"] = lanes
    (out / "startup-read.json").write_text(json.dumps(evidence, indent=2))
    deltas = evidence["nvlink_delta"]
    if not lanes or not all(any(x > 0 for x in series) for series in deltas.values()):
        raise Unobserved("completed READ; inspect raw UCX protocol and NVLink route evidence")


def history_replay(p, d, root, out, source, *, prompt_rows=None, focus_row=None):
    from bench import generate
    from check import rpc, wait_for_idle

    rows = read(source)
    width = len(rows)
    if width not in (1, 4, 8) or (prompt_rows is None and all(r["equal"] for r in rows)):
        raise ValueError("requires original divergent Gate 4 wave")
    if prompt_rows is None:
        prompt_rows = list(range(width))
    if len(prompt_rows) != width or len(set(prompt_rows)) != width:
        raise ValueError("expected one distinct original prompt ID per replay row")
    histories = [r["reference"] for r in rows]
    if [r["request"] for r in rows] != list(range(width)) or any(len(h) != 32 for h in histories):
        raise ValueError("incomplete original token histories")
    shutil.copy2(source, out / "natural-source.json")
    for label in ("reference", "pd"):
        endpoints = [p] if label == "reference" else [p, d]
        for url in endpoints:
            focus = [] if focus_row is None else [prompt_rows.index(focus_row)]
            rpc(url, label, histories, *focus, method="fixed_history")
        try:

            def one(i):
                prompt = [(j * 17 + prompt_rows[i] * 113) % 10000 + 100 for j in range(128)]
                tokens = []
                tag = f"qualhist{i}end"
                if label == "reference":
                    generate(p, prompt, 32, None, [], tokens, request_id=tag)
                else:
                    ticket = uuid.uuid4().hex
                    lease = root / ticket
                    lease.mkdir()
                    try:
                        params = {"rlt_pd_ticket": ticket}
                        generate(p, prompt, 1, params, [], tokens, request_id=tag)
                        generate(d, prompt + tokens[:1], 31, params, [], tokens, request_id=tag)
                    finally:
                        shutil.rmtree(lease)
                if tokens != histories[i]:
                    raise AssertionError("history not enforced")

            with ThreadPoolExecutor(width) as pool:
                list(pool.map(one, range(width)))
            wait_for_idle(endpoints)
        finally:
            for url in endpoints:
                rpc(url, "off", [], method="fixed_history")

    def load(label):
        result = {}
        for f in out.glob(f"fixed-{label}-*.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                key = r["row"], r["position"]
                if key in result:
                    raise AssertionError("duplicate sampler observation")
                result[key] = r
        expected = {(i, pos) for i in range(width) for pos in range(127, 159)}
        if result.keys() != expected:
            raise Unobserved("incomplete fixed logits coverage")
        return result

    ref, got = load("reference"), load("pd")
    diffs = [
        dict(reference=ref[k], pd=got[k])
        for k in sorted(ref, key=lambda k: (k[1], k[0]))
        if ref[k]["sha"] != got[k]["sha"]
    ]
    (out / "first-divergence.json").write_text(
        json.dumps(
            dict(
                width=width,
                compared=len(ref),
                differences=len(diffs),
                first=next(iter(diffs), None),
            ),
            indent=2,
        )
    )
