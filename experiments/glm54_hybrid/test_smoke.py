"""CPU contracts for the two-node launcher, no driver or model files required."""

import asyncio
import json
import signal
import sys
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
from torch.distributed import HashStore

from . import engine, host, node


def inventory():
    return [
        dict(
            rank=r,
            dp=r // 8,
            tp=r % 8,
            node=r // 8,
            topology=[8, 2, 16],
            worker="LoopNPUWorker",
            runner="LoopNPUModelRunner",
            state="LoopGlmAscendModelState",
            backbone="LoopGlmModel",
            proxy=True,
            mode="FULL_DECODE_ONLY",
            sizes=[1, 2, 4, 8, 16, 32],
            graphs=24,
            async_scheduling=True,
            kv_dtype="int8",
            utilization=0.96,
            automatic=True,
            kv_blocks=320,
            kv_tokens=10240,
            peak_mib=51200,
            counts={s: [0, 0, 0] for s in engine.STAGES},
        )
        for r in range(16)
    ]


def test_native_engine_arguments():
    from vllm.engine.arg_utils import AsyncEngineArgs

    head = "192.0.2.5"
    for i in range(2):
        config = engine.options(head, i)
        args = AsyncEngineArgs.from_cli_args(Namespace(**config))
        assert args.data_parallel_address == head
        assert args.data_parallel_size_local == 1 and args.data_parallel_size == 2
        assert args.data_parallel_start_rank == (1 if i else None)
        assert args.data_parallel_rank is None
        assert args.data_parallel_external_lb is False and args.data_parallel_hybrid_lb is False
        assert args.enable_expert_parallel and args.tensor_parallel_size == 8
        assert args.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
        assert args.num_gpu_blocks_override is None and args.gpu_memory_utilization == 0.96


def test_cross_node_placement():
    rows = inventory()
    engine.validate(rows)
    with pytest.raises(RuntimeError):
        engine.validate(rows[:-1])
    for field, bad in [
        ("node", 0),
        ("tp", 1),
        ("automatic", False),
        ("graphs", 20),
        ("proxy", False),
    ]:
        with pytest.raises(RuntimeError):
            engine.validate([*rows[:-1], {**rows[-1], field: bad}])


def test_manifest_and_local_ip(tmp_path, monkeypatch):
    monkeypatch.setenv("PR3_IMAGE", "trusted")
    monkeypatch.setenv("PR3_SHA", "abc")
    monkeypatch.setattr(
        host,
        "read",
        lambda *args: json.dumps([{"ifname": "eth_test", "addr_info": [{"local": "192.0.2.11"}]}]),
    )
    assert host.local_network(["192.0.2.10", "192.0.2.11"]) == (1, "eth_test")
    with pytest.raises(RuntimeError):
        host.local_network(["192.0.2.12", "192.0.2.13"])
    assert node.identity("link", tmp_path)
    for name in ("config.json", "quant_model_description.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"tensor"}}')
    with pytest.raises(FileNotFoundError):
        node.identity("smoke", tmp_path)
    (tmp_path / "tensor").write_bytes(b"test")
    first = node.identity("smoke", tmp_path)
    (tmp_path / "tensor").write_bytes(b"test2")
    assert first != node.identity("smoke", tmp_path)


def test_peer_shutdown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = HashStore()
    peer = (
        "import signal,time,sys; "
        f"signal.signal({int(signal.SIGTERM)},lambda *_: sys.exit(0)); time.sleep(60)"
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(node.phase, store, rank, "smoke", [sys.executable, "-c", program], 10)
            for rank, program in enumerate(["import time; time.sleep(1.5)", peer])
        ]
        for job in jobs:
            job.result(timeout=12)


def test_both_idle_roles_and_drift_reporting(tmp_path, monkeypatch):
    from vllm.v1.engine.async_llm import AsyncLLM

    class FakeEngine:
        def __init__(self):
            self.rows = inventory()
            self.engine_core = self
            self.closed = False

        async def call_utility_all_async(self, *args):
            assert args[:2] == ("collective_rpc", "pr3_snapshot")
            return deepcopy([self.rows[:8], self.rows[8:]])

        def shutdown(self):
            self.closed = True

    stub = FakeEngine()

    async def generate(session, request, dp, length, budget):
        assert session is stub
        if request.startswith(("solo", "reverse")):
            for row in stub.rows:
                for key, count in row["counts"].items():
                    if dp == row["dp"]:
                        count[0] += 7
                        count[2] += 7
                    elif key != "core0":
                        inc = 14 if key == "core1" else 7
                        count[0] += inc
                        count[1] += inc
        elif request in ("skew-0", "tail-0"):
            for row in stub.rows:
                for count in row["counts"].values():
                    count[0] += 1
                    count[2] += 1
        return {"digest": str(dp)}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PR3_SHA", "abc")
    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(AsyncLLM, "from_engine_args", lambda *args: stub)
    asyncio.run(engine.measure(engine.options("192.0.2.2", 0)))
    result = json.loads((tmp_path / "feedback.json").read_text())
    assert result["status"] == "COLLECTED" and not result["same_solo_output"] and stub.closed
    assert list(result["cases"]) == ["solo", "skew", "tail", "reverse"]
    rows = inventory()
    assert engine.deltas(rows, rows, 0)["issues"]
    after = deepcopy(rows)
    for row in after[8:]:
        row["counts"]["core0"][0] += 1
    issues = engine.deltas(rows, after, None)["issues"]
    assert "ep_replay_disagreement" in issues and "no_live_decode_on_replica" in issues
