"""Smoke the evidence harness without hardware, network, a container or weights."""

import asyncio
import inspect
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_opt import host, matrix, npu, run
from experiments.glm54_opt.compare import compare
from experiments.glm54_opt.evidence import evidence, stage_counts


def test_manifest_and_runtime_options():
    from vllm.engine.arg_utils import AsyncEngineArgs

    assert set(matrix.TESTS) == set(run.PINS)
    assert len(set(run.PINS.values())) == 14
    args = inspect.signature(AsyncEngineArgs).parameters
    for topic in matrix.TESTS.keys() - matrix.TENSOR_ONLY:
        for control in [False, True] if topic in matrix.CONTROLS else [False]:
            options = matrix.engine_options(topic, control=control)
            assert set(options) <= args.keys()
            assert "num_gpu_blocks_override" not in options
            assert "kv_cache_memory_bytes" not in options
            assert options["enable_prefix_caching"] == (topic == "prefix" and not control)
            assert options["async_scheduling"] and not options["enforce_eager"]
            assert all(
                max(p.lengths) + p.output <= options["max_model_len"]
                and len(p.lengths) <= options["max_num_seqs"]
                for p in matrix.points(topic)
            )
    kv = matrix.engine_options("kv", headroom_mib=512)
    assert kv["additional_config"]["rlt_ascend_kv_headroom_bytes"] == 512 * 1024**2
    with pytest.raises(ValueError):
        matrix.engine_options("prefix", headroom_mib=512)
    with pytest.raises(ValueError):
        matrix.engine_options("decode", sizes=[1, 5, 4, 32])
    assert matrix.engine_options("decode", sizes=[1, 3, 7, 32])["compilation_config"][
        "decode_cudagraph_capture_request_sizes"
    ] == [1, 3, 7, 32]


def test_entry_points_and_argv(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/pyproject.toml").write_bytes(Path("pyproject.toml").read_bytes())
    (dist,) = npu.plugins(tmp_path).glob("*.dist-info")
    assert "vllm_rlt.plugin:register" in (dist / "entry_points.txt").read_text()
    cmd = host.command("cid", tmp_path, "/models/local path")
    assert cmd[:2] == ["docker", "exec"]
    assert "MODEL_DIR=/models/local path" in cmd
    assert "HF_HUB_OFFLINE=1" in cmd
    assert cmd[-4:] == ["cid", "python3", "-m", "glm54_opt.npu"]


def test_host_process_table():
    board = "HBM-Usage\n" + "".join(f"| {n} 910B3 | OK | 3530 / 65536 |\n" for n in range(8))
    board += "| Process id |\n"
    clear = "".join(f"| No running processes found in NPU {i} |\n" for i in range(8))
    assert host.inventory(board + clear) == (True, [3530] * 8)
    assert not host.inventory(board + clear + "| 0 0 | 345 | other |\n")[0]
    assert not host.inventory(board + clear.splitlines()[0])[0]
    assert not host.inventory(board.replace("OK", "FAULT", 1) + clear)[0]


def test_cpu_failure_keeps_other_topics(monkeypatch, tmp_path):
    def fake(topic, path):
        if topic == "prefix":
            raise RuntimeError("bad local checkout")
        return run.metadata(path, topic, result="PASS")

    monkeypatch.setattr(run, "cpu_case", fake)
    assert run.cpu(["prefix", "chunk"], tmp_path) == 1
    results = json.loads((tmp_path / "summary.json").read_text())
    assert [r["result"] for r in results] == ["INCOMPLETE", "PASS"]


class Engine:
    errored = False

    def __init__(self):
        self.engine_core = self
        self.calls = 0
        self.hist = {}

    async def generate(self, inputs, params, request_id):
        self.calls += 1
        if request_id == "short-0":
            raise ValueError("invalid input")
        ids = inputs["prompt_token_ids"]
        c = len(ids)
        if c == 128:
            self.hist[128] = self.hist.get(128, 0) + 1
        yield NS(
            finished=True,
            outputs=[NS(token_ids=[self.calls] * params.max_tokens)],
            num_cached_tokens=0,
        )

    async def call_utility_all_async(self, *args):
        if self.calls == 2:
            raise ValueError("lost inventory")
        return [
            [
                dict(
                    rank=i,
                    topology=[8, 8, 1],
                    runner="LoopNPUModelRunner",
                    backbone="LoopGlmModel",
                    async_scheduling=True,
                    mode="FULL_DECODE_ONLY",
                    sizes=list(matrix.DEFAULT_SIZES),
                    prefix=False,
                    kv_blocks=1039,
                    kv_tokens=65503,
                    kv_dtype="int8",
                    utilization=0.96,
                    peak_mib=58000 + i,
                    decode=[],
                    prefill=[
                        dict(op=op, depth=depth, size=128, replays=self.hist.get(128, 0))
                        for op, depth in [("prelude", 0), ("core", 0), ("core", 1), ("coda", 0)]
                    ],
                )
                for i in range(8)
            ]
        ]


def _report(topic, control=False):
    return dict(
        topic=topic,
        sha=run.PINS[topic],
        control=control,
        model_files={"config": "abc"},
        options=matrix.engine_options(topic, control=control),
        notes=[],
        rows=[],
    )


def test_nonfatal_errors_and_divergence_keep_later_points(tmp_path, monkeypatch):
    cases = [matrix.Point(label, (128,), 2) for label in ("one", "short", "repeat", "last")]
    monkeypatch.setattr(npu, "points", lambda topic: cases)
    monkeypatch.setattr("experiments.glm54_opt.evidence.points", lambda topic: cases)
    report = _report("prefill")
    asyncio.run(npu.collect(Engine(), tmp_path, report))
    assert len(report["rows"]) == 4
    first, bad, repeat, last = report["rows"]
    assert first["replays"]["prefill"] == stage_counts(128)
    assert bad["failures"] == 1 and bad["output_tok_s"] is None
    assert repeat["replays"] is None
    assert not last["same_as_first"] and last["prefill_dispatch_matches"]
    assert report["result"] == "INCOMPLETE"
    assert report["evidence"]["assembly"] and (tmp_path / "last-ranks.json").is_file()
    assert ["last", "repeat_divergence"] in report["notes"]


def test_repeat_disagreement_does_not_abort(tmp_path):
    report = _report("prefill")
    asyncio.run(npu.collect(Engine(), tmp_path, report))
    assert report["result"] == "COLLECTED"
    assert len(report["rows"]) == 10 and not report["rows"][-1]["same_as_first"]
    assert report["evidence"]["dispatch_matches"] < report["evidence"]["planned"]
    assert len(json.dumps(report).encode()) < 30_000


def test_replay_delta_needs_all_ranks():
    a = [dict(rank=i, decode=[dict(op="core", depth=0, size=8, replays=1)]) for i in range(8)]
    b = deepcopy(a)
    assert npu.replay_delta(a, b) == {"decode": {}}
    b[-1]["decode"][0]["replays"] += 1
    assert npu.replay_delta(a, b) is None
    assert npu.replay_delta(a[:-1], b[:-1]) is None


def test_prefix_warm_and_isolated_evidence():
    report = _report("prefix")
    report["rows"] = [
        dict(name=p.name, cached=n)
        for p, n in zip(matrix.points("prefix"), (0, 384, 0, 384), strict=True)
    ]
    assert evidence(report)["cold_and_isolated"] and evidence(report)["warm_pages"]
    report["rows"][2]["cached"] = 128
    assert not evidence(report)["cold_and_isolated"]


def test_a_b_comparison_respects_capacity_and_work(tmp_path):
    a = _report("hidden", True)
    b = _report("hidden")
    for data in (a, b):
        asyncio.run(npu.collect(Engine(), tmp_path, data))
    info = {"image_config": "digest"}
    assert compare(a, b, info, info)["rows"][0]["throughput_ratio"] is not None
    b["rows"][0]["output"] -= 1
    assert compare(a, b, info, info)["rows"][0]["throughput_ratio"] is None
    b["runtime"]["kv_tokens"] -= 1
    result = compare(a, b, info, info)
    assert result["blocked_by"] == ["kv_tokens"]
    assert not any(r["throughput_ratio"] for r in result["rows"])
