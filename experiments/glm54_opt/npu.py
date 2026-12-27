"""Run offline in an existing Ascend image. Only one engine load per invocation."""

from __future__ import annotations

import asyncio
import configparser
import hashlib
import json
import math
import os
import subprocess as sp
import sys
import time
import traceback
from pathlib import Path

from .evidence import evidence
from .matrix import TENSOR_ONLY, points, prompt, tensor_command


def write(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def plugins(out: Path) -> Path:
    """Expose the pinned source's declared entry points to spawned workers, without pip."""
    import tomllib

    project = tomllib.loads((out / "src/pyproject.toml").read_text())["project"]
    root = out / "plugins"
    name, version = project["name"], project["version"]
    dist = root / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    entries = configparser.ConfigParser(interpolation=None)
    entries.read_dict(project["entry-points"])
    with (dist / "entry_points.txt").open("w") as f:
        entries.write(f)
    return root


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def percentiles(values):
    data = sorted(x for x in values if x is not None)
    if not data:
        return [None, None]
    return [round(data[math.ceil(len(data) * q) - 1], 3) for q in (0.5, 0.95)]


async def request(engine, point, lane):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0,
        seed=0,
        max_tokens=point.output,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    inputs = {"prompt_token_ids": prompt(point.lengths[lane], lane, point.suffix)}
    if point.salt is not None:
        inputs["cache_salt"] = point.salt
    start = time.perf_counter()
    tokens = []
    first = last = cached = None
    finished = False
    async for output in engine.generate(inputs, params, request_id=f"{point.name}-{lane}"):
        (choice,) = output.outputs
        if choice.token_ids:
            last = time.perf_counter()
            first = first or last
            tokens.extend(choice.token_ids)
        if getattr(output, "num_cached_tokens", None) is not None:
            cached = output.num_cached_tokens
        finished = output.finished
    if not finished or first is None or last is None:
        raise ValueError("Incomplete request")
    return dict(
        input_sha256=_hash(inputs),
        tokens=tokens,
        cached=cached,
        ttft_ms=(first - start) * 1000,
        tpot_ms=(last - first) * 1000 / (len(tokens) - 1) if len(tokens) > 1 else None,
    )


async def measure(engine, point, out: Path):
    start = time.perf_counter()
    results = await asyncio.gather(
        *(request(engine, point, i) for i in range(len(point.lengths))), return_exceptions=True
    )
    elapsed = time.perf_counter() - start
    valid = []
    errors = []
    for row in results:
        if isinstance(row, BaseException):
            traceback.print_exception(row)
            errors.append(type(row).__name__)
        else:
            valid.append(row)
    write(out / f"{point.name}.json", valid)
    total = sum(len(r["tokens"]) for r in valid)
    short = sum(len(r["tokens"]) != point.output for r in valid)
    report = dict(
        name=point.name,
        requests=len(results),
        output=total,
        wall_s=round(elapsed, 5),
        input_sha256=_hash([r["input_sha256"] for r in valid]),
        output_sha256=_hash([r["tokens"] for r in valid]),
        output_tok_s=round(total / elapsed, 3) if not errors and not short else None,
        ttft_ms=percentiles(r["ttft_ms"] for r in valid),
        tpot_ms=percentiles(r["tpot_ms"] for r in valid),
        failures=len(errors),
        short=short,
    )
    if errors:
        report["exceptions"] = sorted(set(errors))
    if len(valid) == 1:
        report["cached"] = valid[0]["cached"]
    return report


def _common(ranks, field):
    values = [r.get(field) for r in ranks]
    return values[0] if values and all(x == values[0] for x in values) else None


def replay_delta(before, after):
    """Only report a common count if every observed rank agrees."""
    deltas = {}
    if (
        len(before) != 8
        or {r["rank"] for r in before} != set(range(8))
        or ([r["rank"] for r in after] != [r["rank"] for r in before])
    ):
        return None
    for mode in ("decode", "prefill", "continuation"):
        if mode not in after[0]:
            continue
        staged = []
        for a, b in zip(before, after, strict=True):

            def counter(row):
                return {(e["op"], e["depth"], e["size"]): e["replays"] for e in row[mode]}

            old, new = counter(a), counter(b)
            if old.keys() != new.keys():
                return None
            stage = {}
            for key, count in new.items():
                delta = count - old[key]
                if delta < 0:
                    return None
                if delta:
                    op, depth, size = key
                    stage[f"{op}{depth}/{size}"] = delta
            staged.append(stage)
        if any(item != staged[0] for item in staged):
            return None
        deltas[mode] = staged[0]
    return deltas


async def inventory(engine, out, topic, label):
    replicas = await engine.engine_core.call_utility_all_async(
        "collective_rpc", "opt_snapshot", 120, (topic,), {}
    )
    rows = sorted([r for replica in replicas for r in replica], key=lambda x: x["rank"])
    write(out / f"{label}-ranks.json", rows)
    return rows


def runtime(ranks):
    if not ranks:
        return None
    result = {
        field: _common(ranks, field)
        for field in (
            "topology",
            "runner",
            "backbone",
            "async_scheduling",
            "mode",
            "sizes",
            "kv_blocks",
            "kv_tokens",
            "kv_dtype",
            "utilization",
            "prefix",
        )
    }
    result["ranks"] = [row["rank"] for row in ranks]
    result["peak_mib"] = [row["peak_mib"] for row in ranks]
    for extra in ("plan", "prepared", "chunk_histogram", "overlap", "coda_depths"):
        if extra in ranks[0]:
            result[extra] = _common(ranks, extra)
    if "kv_budget" in ranks[0]:
        result["kv_budget"] = [r["kv_budget"] for r in ranks]
    if ranks[0].get("decode") and "input_copies" in ranks[0]["decode"][0]:
        result["hidden_consumer_copies"] = [
            sum(e["input_copies"] for e in r["decode"] if e["op"] != "prelude") for r in ranks
        ]
        result["linked_stages"] = [sum(e["feeds_next"] for e in r["decode"]) for r in ranks]
    return result


async def _probes(engine, topic, report):
    from benchmarks.glm_depth_probe import AsyncProbe, measure_draft
    from vllm.tokenizers import get_tokenizer

    from benchmarks.chat_template import render_chat_prompt

    tokenizer = get_tokenizer(os.environ["MODEL_DIR"], local_files_only=True)
    text = render_chat_prompt(
        tokenizer,
        [{"role": "user", "content": "What is 17 + 34? Answer using digits only."}],
        enable_thinking=False,
    )
    ids = tuple(tokenizer.encode(text, add_special_tokens=False))
    report["probe_input"] = {"sha256": _hash(ids), "length": len(ids)}

    if topic == "draft":
        return await measure_draft(AsyncProbe(engine).generate, ids, count=16, width=2)
    from benchmarks.glm_dynamic_depth import RoutedProbe, measure_route
    from vllm_rlt.models.glm_loop.depth_router import RoutePolicy

    return await measure_route(RoutedProbe(engine), ids, RoutePolicy(1.0, 3), count=16)


def save(out, report, phase):
    write(out / "progress.json", {"phase": phase})
    write(out / "feedback.json", report)
    print("PHASE", phase, flush=True)


async def collect(engine, out, report):
    topic = report["topic"]
    notes = report["notes"]
    rows = report["rows"]

    async def snapshot(label):
        try:
            snapshot = await inventory(engine, out, topic, label)
            runtime(snapshot)
            return snapshot
        except Exception as exc:
            traceback.print_exc()
            notes.append([label, "inventory", type(exc).__name__])
            return []

    before = await snapshot("before")
    report["initial"] = runtime(before)
    last = before
    seen = {}
    for point in points(topic):
        save(out, report, point.name)
        try:
            row = await measure(engine, point, out)
        except Exception as exc:
            traceback.print_exc()
            row = dict(
                name=point.name, failures=len(point.lengths), exceptions=[type(exc).__name__]
            )
        rows.append(row)
        if row.get("failures") or row.get("short"):
            notes.append([point.name, "incomplete_generation"])
        else:
            key = row["input_sha256"]
            if key in seen:
                row["same_as_first"] = row["output_sha256"] == seen[key]
                if not row["same_as_first"]:
                    notes.append([point.name, "repeat_divergence"])
            seen.setdefault(key, row["output_sha256"])
        write(out / "feedback.json", report)
        if getattr(engine, "errored", False):
            raise RuntimeError("Engine stopped during generation")
        after = await snapshot(point.name)
        try:
            row["replays"] = replay_delta(last, after) if last and after else None
        except (TypeError, KeyError, ValueError):
            traceback.print_exc()
            row["replays"] = None
        if row["replays"] is None:
            notes.append([point.name, "missing_or_inconsistent_rank_delta"])
        last = after
    if topic in ("draft", "depth"):
        save(out, report, "comparison")
        report["probe"] = await _probes(engine, topic, report)
        last = await snapshot("after")
    report["runtime"] = runtime(last)
    report["evidence"] = evidence(report)
    report["result"] = (
        "INCOMPLETE" if any(r.get("failures") or r.get("short") for r in rows) else "COLLECTED"
    )


async def run_engine(out, report):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    model = Path(os.environ["MODEL_DIR"])
    if not model.is_absolute() or not (model / "config.json").is_file():
        raise ValueError("Provide an absolute path to an existing local model")
    report["model_files"] = {
        name: hashlib.sha256((model / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors.index.json")
        if (model / name).is_file()
    }
    save(out, report, "load")
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(model), **report["options"]))
    try:
        await collect(engine, out, report)
    finally:
        save(out, report, "shutdown")
        engine.shutdown()


def tensors(out, report):
    save(out, report, "tensor_check")
    with (out / "tensor.log").open("w") as log:
        code = sp.call(
            [sys.executable, *tensor_command(report["topic"], True)], stdout=log, stderr=sp.STDOUT
        )
    for line in (out / "tensor.log").read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and ("rows" in row or "bytes_per_pair" in row):
            report["rows"].append(row)
    expected = {"anchors": 4, "cdb": 1, "pd": 6}[report["topic"]]
    report["result"] = (
        "COLLECTED" if code == 0 and len(report["rows"]) == expected else "INCOMPLETE"
    )


def main():
    if len(sys.argv) == 1:
        out = Path.cwd()
        paths = [str(out / "src"), str(out), str(plugins(out))]
        if os.getenv("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        os.environ["PYTHONPATH"] = os.pathsep.join(paths)
        os.chdir(out / "src")
        os.execv(sys.executable, [sys.executable, "-m", "glm54_opt.npu", str(out)])
    out = Path(sys.argv[1])
    report = json.loads((out / "run.json").read_text())
    report.update(rows=[], notes=[], result="RUNNING")
    start = time.monotonic()
    try:
        if report["topic"] in TENSOR_ONLY:
            tensors(out, report)
        else:
            asyncio.run(run_engine(out, report))
    except BaseException as exc:
        report.update(result="FAILED", error=type(exc).__name__)
        raise
    finally:
        report["elapsed_s"] = round(time.monotonic() - start, 3)
        save(out, report, "done")
    return int(report["result"] != "COLLECTED")


if __name__ == "__main__":
    raise SystemExit(main())
