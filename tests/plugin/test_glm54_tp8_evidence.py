"""Run the evidence driver with a real loop scheduler and simulated device RPCs."""

import asyncio
import json
from collections import deque
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from experiments.glm54_w import anchors, functional, host, measure, plan, report
from tests.plugin import test_glm_loop_ascend
from tests.plugin._scheduler_helpers import complete, request
from tests.reference import glm54_ascend as toy
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import PreparedBatch

adapter = test_glm_loop_ascend.adapter


def model(adapter):
    m = toy.build(adapter, prelude=26, sharing=4, coda=24)
    m.validate_rlt_runtime()
    return m


def test_bad_anchor_stops_before_consumer(adapter):
    m = model(adapter)
    anchors.check_reorder(m._rlt.buffers)
    audit = anchors.AnchorAudit(2, m._rlt.buffers)
    original = adapter.restore_stage
    audit.install(adapter)
    store = {}
    batch = PreparedBatch((), NS(), NS())
    ids = torch.arange(4)
    for cycle in range(2):
        for op, depth in toy.STAGES:
            spans = tuple(LoopSpan(str(i), cycle, 1, depth) for i in range(3))
            if cycle and op == LoopOp.CORE and depth == 1:
                store["1"][cycle].topk[38].fill_(999)
                with pytest.raises(RuntimeError, match="rank2_restore_38"):
                    toy.stage(m, op, spans, store, ids, ids, prepared=batch)
                break
            toy.stage(m, op, spans, store, ids, ids, prepared=batch)
            if op == LoopOp.CORE and depth == 0:
                assert all(t[:3].eq(anchors.POISON).all() for t in m._rlt.buffers.values())
            if op == LoopOp.CORE and depth == 1:
                assert audit.restored == audit.decode == 3 and audit.padded == 1
    assert audit.close()["pending"] > 0 and adapter.restore_stage is original


def runtime(arm, slots=32):
    rlt = arm == "rlt_tp8"
    return [
        dict(
            rank=i,
            topology=[8, 8, 1],
            runner="LoopNPUModelRunner" if rlt else "NPUModelRunner",
            backbone=(
                "vllm_rlt.models.glm_loop.npu_model.LoopGlmModel"
                if rlt
                else "vllm_ascend.models.glm54.model.Glm54Model"
            ),
            rlt=rlt,
            mode="FULL_DECODE_ONLY",
            sizes=[1, 2, 4],
            async_scheduling=True,
            async_depth=2,
            max_len=4224,
            max_seqs=slots,
            budget=2048,
            chunked=True,
            prefix=False,
            kv_blocks=512,
            kv_tokens=42405,
            kv_dtype="int8",
            utilization=0.96,
            override=None,
            fixed_bytes=None,
            quantization="ascend",
            dtype="torch.bfloat16",
            peak_mib=60000 + i,
            attention=["SFA"],
            replays=dict.fromkeys(measure.STAGES, 0) if rlt else None,
        )
        for i in range(8)
    ]


class Driver:
    def __init__(self, scheduler, drift):
        self.s = scheduler
        self.drift = drift
        self.llm_engine = NS(
            engine_core=NS(
                engine_core=NS(
                    scheduler=scheduler,
                    async_scheduling=True,
                    batch_queue_size=2,
                    batch_queue=deque(),
                    deferred_step=None,
                )
            ),
            has_unfinished_requests=lambda: False,
        )
        self.counts = dict.fromkeys(functional.KEYS, 0)
        self.eager = False
        self.iteration = 0

    def get_tokenizer(self):
        return NS(apply_chat_template=lambda *a, **kw: "A", encode=lambda *a, **kw: list(range(25)))

    def collective_rpc(self, name, kwargs=None, timeout=None):
        if name == "start_poison":
            return list(range(8))
        self.eager |= kwargs.get("eager", False)
        rows = runtime("rlt_tp8", 4)
        for row in rows:
            row.update(
                enabled=not self.eager,
                counts=self.counts.copy(),
                live=0,
                states=0,
                packed=False,
                state="LoopGlmAscendModelState",
                anchors=list(anchors.ANCHORS),
                reorder="PASS",
                audit=dict(saved=87, restored=87, padded=3, decode=9, pending=0),
            )
        return rows

    def generate(self, prompts, params, use_tqdm):
        s = self.s
        self.iteration += 1
        for i, p in enumerate(prompts):
            s.add_request(
                request(
                    f"{self.iteration}-{i}",
                    prompt=p["prompt_token_ids"],
                    max_tokens=params.max_tokens,
                )
            )
        queue = self.llm_engine.engine_core.engine_core.batch_queue
        for _ in range(250):
            if s.has_requests():
                item = s.schedule()
                queue.append(item)
                if item.spans and not self.eager and not item.spans[0].prefill:
                    width = {1: 1, 2: 2, 3: 4}[len(item.spans)]
                    name = item.op.value
                    if name == "core":
                        name += str(item.spans[0].depth)
                    self.counts[f"{width}/{name}"] += 1
                if len(queue) < 2:
                    continue
            if queue:
                complete(s, queue.popleft())
            else:
                break
        else:
            pytest.fail("scheduler did not drain")
        results = [
            NS(
                finished=True,
                prompt_token_ids=p["prompt_token_ids"],
                outputs=[NS(token_ids=[42] * params.max_tokens)],
            )
            for p in prompts
        ]
        if self.drift and self.iteration == 3:
            results[0].outputs[0].token_ids[-1] = 43
        return results


@pytest.mark.parametrize("drift", [False, True])
def test_functional(scheduler_factory, adapter, tmp_path, drift):
    s = scheduler_factory(
        text_config=model(adapter).config,
        async_scheduling=True,
        max_num_batched_tokens=2048,
        max_model_len=4224,
        block_size=128,
        num_kv_blocks=256,
        sliding_window=128,
    )
    info = {}
    functional.measure(Driver(s, drift), tmp_path, info, lambda label: None)
    assert info["structure"] == "PASS"
    assert info["consistency"] == ("REVIEW" if drift else "PASS")
    assert info["comparisons"]["graph1_vs_graph0"]["first_diff"] == (15 if drift else None)
    assert len(info["cases"]) == 14
    assert info["cases"]["len2049"]["chunks"] == [2048, 1]
    assert info["cases"]["graph0"]["inflight"] == 2
    assert info["cases"]["padded"]["replays"] == {f"4/{s}": 3 for s in measure.STAGES}
    assert not info["cases"]["eager"]["replays"]
    assert info["poison"]["mismatches"] == 0


class FakeLLM:
    def __init__(self, arm):
        self.ranks = runtime(arm)
        self.engine_core = NS(call_utility_all_async=self.rpc)

    async def rpc(self, *args):
        return [deepcopy(self.ranks)]

    async def generate(self, prompt, params, **kwargs):
        for r in self.ranks:
            if r["rlt"]:
                for k in measure.STAGES:
                    r["replays"][k] += 1
        n = params.max_tokens if params.ignore_eos else 12
        for length, end in [(1, None), (n - 1, "length" if params.ignore_eos else "stop")]:
            yield NS(
                outputs=[NS(token_ids=[3] * length, finish_reason=end)],
                finished=bool(end),
                metrics=NS(num_preemptions=0),
            )


@pytest.mark.parametrize("name", list(plan.PLANS))
def test_waves_and_reports(name, tmp_path):
    cases, repeats = plan.PLANS[name]
    inputs = [dict(conversations=[dict(value="private_input", **{"from": "human"})])] * 256
    prompts, manifest = measure.prepare(NS(encode=lambda *a, **kw: [10, 11]), inputs, cases)
    assert len(prompts[4096][0]) == 4096
    jobs = {}
    for arm in plan.ARMS:
        folder = tmp_path / arm
        folder.mkdir()
        job = jobs[arm] = dict(status="PASS", release="PASS", corpus=manifest)
        asyncio.run(
            measure.collect(FakeLLM(arm), folder, arm, name, prompts, job, lambda label: None)
        )
        data = [json.loads(line) for line in (folder / "waves.jsonl").read_text().splitlines()]
        assert len(data) == len(cases) * (repeats + 1)
        assert (
            sum(len(w["requests"]) for w in data if w["wave"])
            == sum(c.requests for c in cases) * repeats
        )
        assert [len(w["requests"]) for w in data if not w["wave"]] == [8] * len(cases)
    result = report.compare(name, jobs)
    assert len(result["pairs"]) == len(cases)
    assert (result["numeric_hits"] is None) == (name == "snapshot")
    text = report.render(
        dict(
            jobs=jobs,
            comparison=result,
            plan=name,
            status="COLLECTED",
            product_sha="product",
            harness="tests",
        )
    )
    assert len(text.encode()) < 28000 and "private_input" not in text and "token_ids" not in text
    jobs["native_tp8"]["kv"] = {"kv_blocks": 123}
    assert report.compare(name, jobs)["numeric_hits"] is None
    jobs["native_tp8"]["release"] = "CHECK_LOCALLY"
    assert not report.compare(name, jobs)


def test_modes_and_negative_checks():
    a, b = [plan.options(arm) for arm in plan.ARMS]
    assert b.pop("scheduler_cls").endswith("LoopAsyncScheduler")
    assert b.pop("worker_cls").endswith("LoopNPUWorker")
    assert a == b and a["async_scheduling"] and a["gpu_memory_utilization"] == 0.96
    assert not {"kv_cache_memory_bytes", "num_gpu_blocks_override"} & a.keys()
    assert len(plan.SNAPSHOT) == 5 and len(plan.REQUIRED) == 14
    for field, value in [
        ("rank", 0),
        ("async_scheduling", False),
        ("override", 512),
        ("prefix", True),
        ("rlt", False),
        ("kv_blocks", 0),
    ]:
        rows = runtime("rlt_tp8")
        rows[4][field] = value
        with pytest.raises(measure.CheckFailed):
            measure.validate(rows, "rlt_tp8")


def test_runtime_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "ROOT", tmp_path / "repo")
    args = NS(
        mount=(tmp_path, tmp_path), model=tmp_path, plan="snapshot", sharegpt=tmp_path / "data"
    )
    for arm in plan.ARMS:
        cmd = host.command(args, "cid", arm)
        assert "timeout" not in cmd
        assert "VLLM_ENABLE_V1_MULTIPROCESSING=1" in cmd
        assert any(s.endswith(",rlt" if arm == "rlt_tp8" else ",ascend_model") for s in cmd)
    args.plan = "functional"
    cmd = host.command(args, "cid", "rlt_tp8")
    assert "timeout" in cmd and "VLLM_ENABLE_V1_MULTIPROCESSING=0" in cmd


class DiagnosticLLM(FakeLLM):
    async def rpc(self, *args):
        (rows,) = await super().rpc(*args)
        for row in rows:
            if row["rlt"]:
                row["kv_blocks"] += 1
                row["replays"]["core0"] = 0
        return [rows]

    async def generate(self, prompt, params, **kwargs):
        async for event in super().generate(prompt, params, **kwargs):
            choice = event.outputs[0]
            if self.ranks[0]["rlt"]:
                choice.token_ids = [42] * len(choice.token_ids)
                if kwargs["request_id"].startswith(("W2-", "W7-")):
                    # Unexpected early stop on fixed W2, valid one-token EOS on W7.
                    choice.finish_reason = "stop"
                    event.finished = True
                    yield event
                    return
            yield event


@pytest.mark.parametrize("name", ["snapshot", "full"])
def test_diagnostics_do_not_block_later_cases_or_arms(name, tmp_path, monkeypatch):
    cases, repeats = plan.PLANS[name]
    corpus = tmp_path / "data.json"
    corpus.touch()
    monkeypatch.setattr(host, "WORK", tmp_path)
    monkeypatch.setattr(host, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(host, "RUN", tmp_path / "run")
    monkeypatch.setattr(host, "container", lambda args: ("cid", "original"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"1"}, [3445] * 8))
    monkeypatch.setattr(host, "read", lambda *args: "pin" if args[-1] == "HEAD" else "")
    monkeypatch.setattr(host, "read_sharegpt", lambda *args: [{}] * 256)

    async def execute(folder, arm, plan, info, mark):
        info["corpus"] = {"inputs_sha256": "same"}
        prompts = {case.width: [[1]] * 256 for case in cases}
        await measure.collect(DiagnosticLLM(arm), folder, arm, plan, prompts, info, mark)

    def supervise(cmd, folder):
        monkeypatch.setenv("W_RUN", str(folder))
        monkeypatch.setenv("W_ARM", folder.name)
        monkeypatch.setenv("W_PLAN", name)
        return measure.main(), [63000] * 8

    monkeypatch.setattr(measure, "execute", execute)
    monkeypatch.setattr(host, "supervise", supervise)
    args = NS(plan=name, commit="pin", sharegpt=corpus, mount=(tmp_path, tmp_path), model=tmp_path)
    assert host.execute(args) == 0
    result = json.loads((host.RUN / "summary.json").read_text())
    assert result["status"] == "COLLECTED" and not result["comparison"]["kv_matched"]
    for arm in plan.ARMS:
        assert result["jobs"][arm]["release"] == "PASS"
        waves = (host.RUN / arm / "waves.jsonl").read_text().splitlines()
        assert len(waves) == len(cases) * (repeats + 1)
    rows = result["jobs"]["rlt_tp8"]["cases"]
    assert "invalid_rlt_decode_counters" in rows["W1-C1-N8"]["warnings"]
    assert "wave1_unexpected_length=64" in rows["W2-C32-N64"]["warnings"]
    assert rows[cases[-1].key]["median"]["tpot50"] is None
    assert "warnings" not in rows[cases[-1].key]
    assert not result["comparison"]["pairs"][cases[-1].key]["same_work"]
    assert "DIAGNOSTIC W1" in (host.RUN / "feedback.md").read_text()
    # Even with equal KV, a diagnostic point cannot pass the numeric screen.
    jobs = result["jobs"]
    jobs["rlt_tp8"]["kv"] = jobs["native_tp8"]["kv"]
    assert report.compare(name, jobs)["pairs"]["W1-C1-N8"]["numeric_floor"] is None


def test_replay_disagreement_only_softens_performance_inventory(tmp_path):
    engine = FakeLLM("rlt_tp8")
    engine.ranks[3]["replays"]["core1"] += 1
    row, _ = asyncio.run(measure.inventory(engine, "rlt_tp8", tmp_path, "example"))
    assert row["replays"] is None
    with pytest.raises(measure.CheckFailed, match="inconsistent_tp_rank"):
        measure.validate(engine.ranks, "rlt_tp8")


@pytest.mark.parametrize(
    ("finished", "reason", "tokens", "error"),
    [
        (True, "abort", [1], "invalid_w_completion"),
        (True, "stop", [], "invalid_w_completion"),
        (True, "length", [1, 2, 3], "invalid_w_completion"),
        (False, None, [1], "missing_w_final"),
    ],
)
def test_broken_request_is_not_a_diagnostic(finished, reason, tokens, error):
    async def generate(*args, **kwargs):
        yield NS(finished=finished, outputs=[NS(token_ids=tokens, finish_reason=reason)])

    with pytest.raises(measure.CheckFailed, match=error):
        asyncio.run(measure.request(NS(generate=generate), [5], NS(max_tokens=2), "w", None))


def test_oversized_handoff_preserves_report(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "RUN", tmp_path)
    summary = dict(plan="full", status="RUNNING", product_sha="sha", harness="glm54_w", jobs={})
    summary["error"] = "x" * host.FEEDBACK_LIMIT
    host.save(summary)
    assert (tmp_path / "feedback.md").stat().st_size < host.FEEDBACK_LIMIT
    assert (tmp_path / "feedback.full.md").read_text() == report.render(summary)
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_transient_release_sample_is_not_a_failed_arm(monkeypatch):
    from unittest.mock import Mock

    sample = Mock(side_effect=[TimeoutError(), ({"1"}, [3445] * 8)])
    monkeypatch.setattr(host, "idle", sample)
    monkeypatch.setattr(host.time, "sleep", lambda _: None)
    monkeypatch.setattr(host, "container", lambda args: ("cid", "original"))
    assert host.release(NS(), ("cid", "original"), {"1"}) == ("PASS", [3445] * 8)


@pytest.mark.parametrize(
    ("rc", "status", "released", "expected"),
    [
        (0, "PASS", True, "PASS"),
        (2, "REVIEW", True, "REVIEW"),
        (-11, "PASS", True, "FAIL"),
        (0, "PASS", False, "FAIL"),
        (3, "STOPPED", True, "STOPPED"),
    ],
)
def test_host_release(tmp_path, monkeypatch, rc, status, released, expected):
    monkeypatch.setattr(host, "RUN", tmp_path)
    monkeypatch.setattr(host, "RELEASE_S", 0)
    monkeypatch.setattr(host, "container", lambda args: ("cid", "original"))
    pids = iter([{"1"}, {"1"} if released else {"1", "2"}])
    monkeypatch.setattr(host, "idle", lambda cid: (next(pids), [3450] * 8))
    monkeypatch.setattr(host, "command", lambda *args: [])
    monkeypatch.setattr(host, "supervise", lambda *args: (rc, [59000] * 8))
    monkeypatch.setattr(
        host,
        "progress",
        lambda folder: dict(
            plan="functional",
            arm="rlt_tp8",
            phase="done",
            structure="PASS",
            status=status,
            consistency=status,
        ),
    )
    job = host.run_arm(NS(plan="functional"), ("cid", "original"), "rlt_tp8")
    assert job["status"] == expected
    assert job["release"] == ("PASS" if released else "CHECK_LOCALLY")


def test_no_second_arm_after_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "WORK", tmp_path)
    monkeypatch.setattr(host, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(host, "RUN", tmp_path / "run")
    monkeypatch.setattr(host, "container", lambda args: ("cid", "original"))
    monkeypatch.setattr(host, "read", lambda *args: "pin" if args[-1] == "HEAD" else "")
    monkeypatch.setattr(host, "read_sharegpt", lambda *args: [{}] * 256)
    corpus = tmp_path / "inputs.json"
    corpus.touch()

    def finish(args, identity, arm):
        assert arm == "native_tp8"
        (tmp_path / "STOP").touch()
        return dict(status="PASS", release="PASS")

    monkeypatch.setattr(host, "run_arm", finish)
    assert (
        host.execute(NS(plan="snapshot", commit="pin", sharegpt=corpus, mount=(tmp_path, tmp_path)))
        == 3
    )
    assert "STOPPED" in (tmp_path / "run" / "feedback.md").read_text()
