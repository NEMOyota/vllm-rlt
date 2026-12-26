"""Run the W-series driver without weights, accelerators or private prompts."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_ascend import m1, m1_job, w_plan, w_report, w_series
from experiments.glm54_ascend.check_sharegpt import read_sharegpt
from experiments.glm54_ascend.native_smoke import CheckFailed


def corpus():
    return [
        {
            "conversations": [
                {"from": "gpt", "value": "private reply"},
                {"from": "human", "value": f"private input {i}"},
            ][:: 1 if i % 2 else -1]
        }
        for i in range(256)
    ]


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens and text.startswith("private input ")
        return [int(text.split()[-1])]


def test_frozen_inputs_and_boundaries(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps(corpus()))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = read_sharegpt(path, digest)
    with pytest.raises(ValueError, match="SHA-256"):
        read_sharegpt(path, "a" * 64)
    prompts, meta = w_series.prepare(Tokenizer(), rows)
    assert prompts[None] == [[i] for i in range(256)]
    assert prompts[4096][1] == (list(range(1, 256)) + [0]) * 16
    assert prompts[128][3] == prompts[1024][3][:128]
    for c in w_plan.CASES:
        assert len(prompts[c.width]) >= c.requests
        assert all(len(ids) + c.cap <= w_plan.MAX_MODEL_LEN for ids in prompts[c.width])
    assert meta != w_series.prepare(Tokenizer(), rows[::-1])[1]
    with pytest.raises(CheckFailed, match="256"):
        w_series.prepare(Tokenizer(), rows[:-1])
    with pytest.raises(CheckFailed, match="overflow"):
        w_series.prepare(NS(encode=lambda *a, **kw: [1] * 4096), rows)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_plan_and_paired_engines(tmp_path):
    assert [c.key for c in w_plan.REQUIRED] == [
        "W1-C1-N8",
        "W1-C1-N64",
        "W2-C32-N64",
        "W3-C1-N8",
        "W3-C1-N64",
        "W3-C4-N8",
        "W3-C16-N32",
        "W4-C32-N64",
        "W5-C8-N32",
        "W5-C8-N64",
        "W6-C8-N64",
        "W6-C8-N256",
        "W7-C32-N64",
        "W7-C32-N256",
    ]
    assert {c.concurrency for c in w_plan.CASES if c.width == 128} == {1, 4, 8, 16, 32}
    assert sum(c.requests for c in w_plan.CASES) * w_plan.REPEATS == 3720
    for layout, dp in (("tp8", 1), ("dp4", 4)):
        native, rlt = m1.ROUNDS["w-" + layout]
        for job in (native, rlt):
            env = m1.environment(tmp_path, job)
            assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
            assert (env["VLLM_PLUGINS"] == m1.RLT_PLUGINS) == (job == rlt)
        a = m1_job.options(native, 2048)
        b = m1_job.options(rlt, 2048)
        assert b.pop("worker_cls").endswith(".LoopNPUWorker")
        assert b.pop("scheduler_cls").endswith(".LoopScheduler")
        assert a == b and not a["async_scheduling"] and not a["enforce_eager"]
        assert a["tensor_parallel_size"] * dp == 8 and a["enable_expert_parallel"]
        assert a["num_gpu_blocks_override"] * dp == 512
        assert a["max_model_len"] >= 4096 + 128
        assert a["max_num_seqs"] * dp == 32
        assert max(a["compilation_config"]["decode_cudagraph_capture_request_sizes"]) == 32 // dp


class Stream:
    def __init__(self, dp=1, broken=False):
        self.dp = dp
        self.broken = broken
        self.n = self.active = self.peak = 0

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        index = int(request_id.split("-")[-1])
        assert data_parallel_rank == (index % self.dp if self.dp > 1 else None)
        assert params.output_kind.name == "DELTA"
        assert not params.detokenize and params.temperature == params.seed == 0
        natural = request_id.startswith(("W6", "W7"))
        assert params.ignore_eos != natural
        if natural:
            assert prompt["prompt_token_ids"] == [index]
        self.n += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        yield NS(outputs=[NS(token_ids=[23])], finished=False)
        self.active -= 1
        stop = natural or self.broken
        choice = NS(
            token_ids=[44] * (1 if stop else params.max_tokens - 1),
            finish_reason="stop" if stop else "length",
        )
        yield NS(outputs=[choice], finished=True, metrics=NS(num_preemptions=0))


def test_errors_cancel_the_wave():
    case = w_plan.REQUIRED[0]
    with pytest.raises(CheckFailed, match="invalid_w_completion_completed_0"):
        asyncio.run(w_series.wave(Stream(broken=True), case, [[1]] * 8, 1, 1))


def test_per_wave_medians_latency_directions_and_reduced_work():
    requests = [
        dict(output=1, ttft_ms=10, tpot_ms=None, e2e_ms=10, preemptions=None),
        dict(output=3, ttft_ms=30, tpot_ms=4, e2e_ms=38, preemptions=2),
    ]
    wave = w_report.wave_metrics(dict(requests=requests, wall_s=0.5))
    assert wave["tok_s"] == 8 and wave["req_s"] == 4 and wave["preemptions"] is None
    assert wave["ttft50"] == 20 and wave["ttft95"] == 29 and wave["tpot50"] == 4
    single = w_report.wave_metrics(dict(requests=requests[:1], wall_s=1))
    assert w_report.aggregate([single] * 3)["median"]["tpot50"] is None
    case = "W7-C32-N64"

    def arm(rates, **kw):
        waves = [dict(wave, tok_s=r, completed=64, **kw) for r in rates]
        return dict(status="PASS", runtime={}, corpus={}, cases={case: w_report.aggregate(waves)})

    def compare(rates, **kw):
        result = w_report.compare(dict(native_tp8=arm([10, 12, 11]), rlt_tp8=arm(rates, **kw)))
        return result["tp8"]["cases"][case]

    assert compare([14, 13, 15])["gain_candidate"]
    assert not compare([14, 13, 12])["gain_candidate"]
    assert not compare([14, 13, 15], tokens=3)["gain_candidate"]
    assert compare([14, 13, 15], tpot95=8)["ratios"]["tpot95"] == 0.5
    assert not compare([14, 13, 15], ttft95=34)["numeric_floor"]
    assert compare([14, 13, 15], tpot50=None)["numeric_floor"] is None


def test_full_controller_with_four_fake_engines(tmp_path, monkeypatch):
    prompts, manifest = w_series.prepare(Tokenizer(), corpus())
    monkeypatch.setenv("MODEL_DIR", "/unused")
    env = dict(
        git_sha="a" * 40,
        dirty=False,
        before={},
        interfaces=["file sha256=x"],
        unresolved=[],
        checkpoint={"errors": []},
    )
    monkeypatch.setattr(m1, "fingerprint", lambda *_: env)
    monkeypatch.setattr(m1, "check_idle", lambda *a, **k: None)
    waits = []
    monkeypatch.setattr(m1, "wait_for_hbm", lambda *a, **k: waits.append(1))
    monkeypatch.setattr(w_series, "verify_inventory", lambda *a: {})
    loaded = []

    def offline(run, job, timeout, row):
        loaded.append(job)
        cfg = row["engine"]
        engine = Stream(cfg["data_parallel_size"])

        async def workers(_engine, method):
            if method == "glm54_inventory":
                return []
            return [
                dict(
                    rank=i,
                    mode="FULL_DECODE_ONLY",
                    sizes=[1, 2, 4],
                    max_len=4224,
                    max_seqs=cfg["max_num_seqs"],
                    attention=["SFA"],
                    stage_replays=engine.n,
                    peak_allocated_mib=62000,
                )
                for i in range(8)
            ]

        monkeypatch.setattr(w_series, "all_workers", workers)
        row.update(corpus=manifest)
        asyncio.run(w_series.measure(engine, run, job, cfg, row, prompts))
        row.update(status="PASS", exit=0)
        assert engine.n == 3720 + 8 * 17 and engine.peak == 32
        assert sum(1 for _ in (run / f"{job}-waves.jsonl").read_text().splitlines()) == 68
        assert row["cases"]["W7-C32-N256"]["waves"][0]["tokens"] == 512

    monkeypatch.setattr(m1, "offline", offline)
    args = argparse.Namespace(
        round="w-both",
        dry_run=False,
        exclusive=True,
        gsm_limit=0,
        timeout=999,
        baseline=None,
        expect_fingerprint=m1.identity(env),
        allow_unpinned=False,
        one_pass_base_sha=None,
    )
    summary = dict(round=args.round, elapsed_s=1, exit=2)
    m1.run_plan(tmp_path, args, summary)
    assert loaded == list(w_plan.W_JOBS) and len(waits) == 3
    assert summary["w_complete"] and summary["status"] == "INCOMPLETE"
    feedback = m1.feedback(summary)
    assert "private" not in feedback and "W7-C32-N256" in feedback and "DP4/TP8" in feedback
    assert len(feedback.encode()) < m1.TOTAL_LIMIT
    assert all(len(v["cases"]) == 17 for v in summary["comparison"].values())
    summary["jobs"]["rlt_dp4"]["runtime"]["sizes"] = [1]
    assert not w_report.compare(summary["jobs"])["dp4"]["matched"]
