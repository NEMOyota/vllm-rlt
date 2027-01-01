"""CPU contracts for the offline two-host snapshot."""

import asyncio
import json
import sys
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from torch.distributed import HashStore

from . import engine, export, host, observe, snapshot, traces, workload
from .test_smoke import inventory


def test_config_three_arms():
    from vllm.engine.arg_utils import AsyncEngineArgs

    for arm in ("C", "B", "N"):
        for rank in (0, 1):
            config = engine.options("192.0.2.1", rank, arm=arm)
            parsed = AsyncEngineArgs.from_cli_args(Namespace(**config))
            assert ("worker_cls" in config) == ("scheduler_cls" in config) == (arm != "N")
            assert parsed.data_parallel_size == (1 if arm == "B" else 2)
            assert parsed.data_parallel_start_rank == (1 if arm != "B" and rank else None)
            assert parsed.data_parallel_rank is None
            assert parsed.num_gpu_blocks_override is None
            assert parsed.gpu_memory_utilization == 0.96
            assert parsed.async_scheduling and parsed.enable_expert_parallel
            assert parsed.max_num_batched_tokens == 2048 and parsed.max_num_seqs == 32
            assert parsed.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"


def test_tail_real_dummy_and_restore():
    from vllm.config import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.model_runner import LoopModelRunner

    class Runner:
        _loop_states = {}
        _draft_states = {}
        _loop_cudagraph_manager = None
        _loop_input_builder = NS(clear_prepared_batch=lambda: None)
        execute_dp_dummy_batch = LoopModelRunner.execute_dp_dummy_batch

        def _execute_loop_group(self, step):
            step.apply_dp_graph_mode(CUDAGraphMode.NONE, 1)
            return 99

    runner = Runner()
    window = observe.Window(0, "tail")
    window.install(runner)

    def dummy():
        loop_execution.get().apply_dp_graph_mode(CUDAGraphMode.FULL, 4)

    runner.execute_dp_dummy_batch(LoopOp.PRELUDE, run_dummy=dummy)
    step = LoopExecution(LoopOp.PRELUDE, (LoopSpan("id", 2048, 1, 0, prefill=True),), {}, {})
    assert runner._execute_loop_group(step) == 99
    calls = window.finish()["calls"]
    assert calls[0]["idle"] and calls[0]["width"] == 4
    assert not calls[1]["idle"] and calls[1]["spans"] == [[2048, 1, True]]
    assert not vars(runner)


def tail_rows():
    rows = []
    for rank in range(16):
        spans = [[0, 25, True], [25, 1, False]] if rank < 8 else [[0, 2048, True], [2048, 1, True]]
        calls = [dict(op="prelude", mode="NONE", idle=False, spans=[span]) for span in spans]
        rows.append(dict(rank=rank, calls=calls, gaps=[]))
    return rows


def test_tail_cross_dp_and_invalid_splits():
    rows = tail_rows()
    assert not observe.check_tail(rows, 2048)["issues"]
    rows[0]["calls"][1]["mode"] = "FULL"
    assert "peer_eager_unverified" in observe.check_tail(rows, 2048)["issues"]
    rows[-1]["calls"][1]["spans"][0][2] = False
    assert "tail_shape_unverified" in observe.check_tail(rows, 2048)["issues"]
    rows[-1]["calls"] = []
    assert "observer_missing" in observe.check_tail(rows, 2048)["issues"]


def test_input_contract(tmp_path, monkeypatch):
    tokenizer = NS(encode=lambda value, **kw: NS(ids=list(map(ord, value))))
    data = workload.prepare(tokenizer, None, 4224)
    assert len(data) == 5 and all(len(r) == 4096 for r in data["Long-C64-N128"])
    path = tmp_path / "private.json"
    path.write_text(json.dumps([dict(conversations=[{"from": "human", "value": "abc"}])] * 256))
    assert not workload.corpus_ready(path)
    monkeypatch.setattr(
        workload, "CORPUS_SHA", workload.hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert workload.corpus_ready(path)
    prompts = workload.prepare(tokenizer, path, 4224)
    assert prompts["W7-C32-N64"] == [[97, 98, 99]] * 64 and prompts["W2-C32-N64"][3][:5] == [
        97,
        98,
        99,
        97,
        98,
    ]
    for case in workload.CASES:
        parts = [workload.partition(case, case.requests, i) for i in range(2)]
        assert sorted(i for rows, _ in parts for i in rows) == list(range(case.requests))
        assert sum(c for rows, c in parts if rows) == case.concurrency


def test_intervals_and_pooling():
    a = dict(
        tokens=3,
        gaps=[5, 6],
        ttft=10,
        tpot=5.5,
        e2e=21,
        dp=0,
        finish="length",
        preemptions=1,
        coalesced=0,
    )
    b = dict(a, ttft=700, dp=1, gaps=[1001], coalesced=1, preemptions=None)
    result = workload.summary([a, a, b], 3)
    assert result["ttft"] == [10, 631] and result["itl"][-1] == 1001
    assert result["tok_s"] == 3 and result["gaps_gt_1s"] == 1
    assert result["preemptions"] is None and result["coalesced"] == 1


def test_two_independent_endpoints():
    store = HashStore()

    def run(node):
        peers = snapshot.Peers(node, store)
        stamp = peers.start("a")
        if node:
            time.sleep(0.02)
        window = peers.end("a", stamp)
        return window, peers.exchange("b", node)

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [0, 1])
    assert a == b and a[1] == [0, 1] and a[0] >= 0.018


def test_graph_deltas():
    before = worker_rows("C")
    after = deepcopy(before)
    for row in after:
        for s in engine.STAGES:
            row["counts"][s] = [2, 1, 2, 6]
    lanes, gaps = observe.replay(before, after)
    assert lanes == [[[2, 1, 2, 6]] * 4] * 2 and not gaps
    after[11]["counts"]["core0"][0] += 1
    assert "counter_mismatch_11" in observe.replay(before, after)[1]


def test_collective_totals_and_optional_export(tmp_path):
    assert host.export_profile(tmp_path, None, None, None) == "NO_TRACES"
    data = {
        "step1": {
            "collective": {
                "hcom_allReduce_1@stream1": {
                    "Communication Time Info": {"Transit Time(ms)": 3.0, "Wait Time(ms)": 1},
                    "Communication Bandwidth Info": {"HCCS": {"Transit Size(MB)": 5}},
                },
                "Total": {},
            }
        }
    }
    assert export.rank_stats(data) == {"allreduce": [1, 5, 3, 1, None, 1]}
    with pytest.raises(ValueError):
        export.rank_stats({})


def test_load_estimate_requires_consensus():
    reports = [
        dict(
            rank=r,
            gaps=[],
            experts=dict(
                count=2,
                rejected=[],
                owners=[r],
                choices="same",
                experts=16,
                assigned=4,
                routes={"ALLGATHER": 2},
            ),
        )
        for r in range(16)
    ]
    assert traces.summarize_window("experts", reports)["owner_load"] == [4] * 16
    reports[3]["experts"]["choices"] = "other"
    assert traces.summarize_window("experts", reports)["owner_load"] is None


def test_trace_failure_never_skips_a_call(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu.profiler", None)
    trace = traces.Trace(0, "decode", [])
    trace.before(trace.first, NS())
    assert trace.finish() == [] and trace.gaps


def test_snapshot_bundle(tmp_path):
    from .build_p18 import ENTRY, MODULES, build

    paths = [tmp_path / f"build{i}.pyz" for i in range(2)]
    for path in paths:
        build(path, harness=MODULES, boot=ENTRY)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    root, _ = host.stage(tmp_path, paths[0])
    assert (root / "experiments/glm54_hybrid/snapshot.py").is_file()


def worker_rows(arm, node_idx=0):
    rows = inventory()[: 8 if arm == "B" else 16]
    for r in rows:
        r.update(
            mode="FULL_DECODE_ONLY",
            proxy="LoopDPCudaGraphProxy",
            prefill_graphs=0,
            chunk=2048,
            max_len=4224,
            max_seqs=32,
            loop_source=arm != "N",
            states=0,
            counts={s: [0, 0, 0, 0] for s in engine.STAGES},
        )
        if arm == "N":
            r.update(backbone="Glm54Model", runner="NPUModelRunner", counts=None, states=None)
        if arm == "B":
            r.update(topology=[8, 1, 8], node=node_idx)
    return rows


class Stub:
    core_engines = [b"dp0", b"dp1"]

    def __init__(self, arm):
        self.arm = arm
        self.engine_core = self
        self.submitted = []
        self.aborted = []
        self.closed = False

    def get_tokenizer(self):
        return NS(encode=lambda text, **kw: [2, 4, 5])

    def shutdown(self):
        self.closed = True

    def get_core_engine_for_request(self, r):
        return self.core_engines[len(self.submitted) % 2 if r.dp is None else r.dp]

    async def call_utility_all_async(self, method, name, timeout, args, kwargs):
        if name == "p18_arm":
            (self.label,) = args
            return [list(range(8)), list(range(8, 16))]
        if name == "p18_finish":
            rows = tail_rows()
            if self.label != "tail":
                for r in rows:
                    r.update(gaps=["unsupported"])
        else:
            rows = worker_rows(self.arm)
        return [rows[:8], rows[8:]]

    async def abort(self, label):
        self.aborted.append(label)

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        self.submitted.append((request_id, data_parallel_rank))
        self.get_core_engine_for_request(NS(external_req_id=request_id, dp=data_parallel_rank))
        # Coalesced arrivals, one incomplete request, drift in repeat controls.
        count = params.max_tokens - int(request_id == "W2-C32-N64-0")
        for start in range(0, count, 4):
            await asyncio.sleep(0)
            final = start + 4 >= count
            ids = [int(request_id.endswith("-1"))] * min(4, count - start)
            yield NS(
                request_id=request_id,
                finished=final,
                outputs=[NS(token_ids=ids, finish_reason="length" if final else None)],
            )


@pytest.mark.parametrize("arm", ["C", "N"])
def test_snapshot_one_load_and_issue_isolation(tmp_path, monkeypatch, arm):
    from vllm.v1.engine.async_llm import AsyncLLM

    monkeypatch.chdir(tmp_path)
    Path("identity.json").write_text('{"shard_sizes":"cpu"}')
    monkeypatch.setenv("PR3_SHA", "revision")
    monkeypatch.setenv("P18_PROFILE", "1" if arm == "C" else "0")
    monkeypatch.delenv("P18_CORPUS", raising=False)
    instances = []

    def build(*args, stat_loggers):
        assert stat_loggers
        stub = Stub(arm)
        instances.append(stub)
        return stub

    monkeypatch.setattr(AsyncLLM, "from_engine_args", build)
    asyncio.run(snapshot.measure(engine.options("192.0.2.1", 0, arm=arm), "192.0.2.1", 0, arm))
    (mock,) = instances
    assert mock.closed and mock.aborted == ["abort"]
    assert all(dp is None for key, dp in mock.submitted if key.startswith(("W", "warm-", "Long")))
    report = json.loads(Path("feedback.json").read_bytes())
    assert report["status"] == "REVIEW" and report["cases"]["W2-C32-N64"]["status"] == "REVIEW"
    assert report["cases"]["Long-C64-N128"]["status"] == "COLLECTED"
    assert report["cases"]["W7-C32-N64"]["status"] == "SKIPPED"
    assert report["functional"][0]["repeat_drift"]
    assert report["profile"] == ("REVIEW" if arm == "C" else "NOT_RUN")
    assert Path("feedback.json").stat().st_size < 30000


def test_comparison_prevents_false_speedups():
    from .compare import compare

    case = dict(
        status="COLLECTED",
        inputs="x",
        lengths="y",
        outputs="z",
        tok_s=3,
        tpot=[10, 12],
        ttft=[12, 30],
        itl=[10, 12, 14, 15],
    )
    c = dict(
        status="COLLECTED",
        arm="C",
        cases={"W1": case},
        inventory=[{"kv_tokens": [10] * 16}],
        functional=[{"requests": {"solo": {"ids": [1, 2]}}}],
        host={"child_exit": 0, "release": "PASS"},
    )
    n = deepcopy(c)
    n["arm"] = "N"
    n["cases"]["W1"].update(tok_s=2, ttft=[18, 15])
    n["functional"][0]["requests"]["solo"]["ids"] = [1, 3]
    pair = compare(c, n)
    assert pair["first_difference_zero_based"]["solo"] == 1
    assert pair["cases"]["W1"]["ttft"] == [1.5, 0.5] and pair["cases"]["W1"]["tok_s"] == 1.5
    n["cases"]["W1"]["lengths"] = "mismatch"
    assert compare(c, n)["cases"]["W1"]["status"] == "DIAGNOSTIC"
    n["cases"]["W1"]["lengths"] = "y"
    n["inventory"][0]["kv_tokens"] = [9] * 16
    assert "kv_capacity" in compare(c, n)["gaps"]


def test_native_and_independent_worker_inventory():
    for arm in ("C", "N", "B"):
        config = engine.options("192.0.2.1", 1, arm=arm)
        rows = worker_rows(arm, 1)
        assert not observe.validate(rows, arm, 1, config)
        rows[2]["kv_blocks"] = 0
        with pytest.raises(RuntimeError, match="empty KV"):
            observe.validate(rows, arm, 1, config)


def test_offline_routing_peaks():
    samples = {}
    log = snapshot.stat_logger(samples)(None, 1)
    for n in [1, 3, 2]:
        log.record(
            NS(
                num_running_reqs=n,
                num_waiting_reqs=4 - n,
                kv_cache_usage=n / 4,
                num_preempted_reqs=1,
            ),
            None,
        )
    assert samples == {1: dict(running=3, waiting=3, kv=0.75, preemptions=3)}
