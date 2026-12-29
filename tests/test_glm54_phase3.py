"""Exercise the actual Phase 3 drivers with a CPU stream and private synthetic archives."""

import hashlib
import json
import sys
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import (
    historical,
    host,
    measure,
    phase3,
    phase3_worker,
    plan,
    profile_host,
    profile_run,
    v3_memory,
)
from tests.test_glm54_profile import Engine


def test_phase3_plan():
    cfg = ap.phase3_options()
    assert cfg["gpu_memory_utilization"] == 0.96
    assert "num_gpu_blocks_override" not in cfg and "kv_cache_memory_bytes" not in cfg
    assert cfg["async_scheduling"] and cfg["data_parallel_size"] == 1
    assert cfg["tensor_parallel_size"] == 8 and cfg["enable_expert_parallel"]
    layouts = ap.phase3_layouts()
    assert len({row[:3] for row in layouts}) == len(layouts) == 15
    assert (512, 4, 0, 256) in layouts and all(r[1] < 16 for r in layouts)
    assert [r[0] for r in layouts if r[1] == 1] == [64, 128, 256, 512, 1024]
    assert sum(r[2] > 0 for r in layouts) == 7
    assert json.loads(json.dumps(cfg)) == cfg
    assert "additional_config" not in plan.options("rlt_tp8")


def ranks(count, short=0):
    stages = dict.fromkeys(measure.STAGES, count)
    layouts = ap.phase3_layouts()
    proof = dict(
        dispatch=["NONE"] * 4,
        graph_config="FULL_DECODE_ONLY",
        model_mode="FULL_DECODE_ONLY",
        graphs=24,
        prefill_graphs=60,
        policy="fcfs",
        prefer_running_core=True,
        layouts=[list(r) if len(r) == 4 else [*r, None] for r in layouts],
        prefill={
            ap.layout_key(r[:3]): dict.fromkeys(measure.STAGES, short if r[0] == 128 else 0)
            for r in layouts
        },
    )
    return [
        dict(
            rank=i,
            topology=[8, 8, 1],
            runner="LoopNPUModelRunner",
            backbone="vllm_rlt.models.glm_loop.npu_model.LoopGlmModel",
            rlt=True,
            async_scheduling=True,
            async_depth=2,
            max_len=4224,
            max_seqs=32,
            budget=2048,
            chunked=True,
            prefix=False,
            kv_dtype="int8",
            quantization="ascend",
            dtype="torch.bfloat16",
            mode="FULL_DECODE_ONLY",
            sizes=plan.SIZES,
            override=None,
            fixed_bytes=None,
            utilization=0.96,
            kv_blocks=1039,
            kv_tokens=65503,
            peak_mib=59000 + i,
            attention=["SFA"],
            replays=stages,
            backend_evidence=proof,
        )
        for i in range(8)
    ]


def test_graph_proof_and_missing_counter():
    row = ranks(0)[0]
    layouts = ap.phase3_layouts()
    assert phase3_worker.verified(row, layouts)
    proof = row["backend_evidence"]
    assert phase3_worker.prefill_delta(proof, proof, layouts) == {}
    proof["prefill_graphs"] -= 1
    assert not phase3_worker.verified(row, layouts)
    proof["prefill"].popitem()
    assert phase3_worker.prefill_delta(proof, proof, layouts) is None


def simulate(tmp_path, monkeypatch, fail=None):
    """Mock only external runtime, deployment and device I/O. Time real request waves."""
    work = tmp_path / "p3-optimized.test"
    work.mkdir(mode=0o700)
    repo = work / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("")
    events = []
    folder = work / "run/rlt_tp8"

    class Resident(Engine):
        engine_core = property(lambda self: self)

        @classmethod
        def from_engine_args(cls, args):
            assert args.worker_extension_cls.endswith("phase3_worker.Phase3Worker")
            events.append("load")
            return cls()

        async def call_utility_all_async(self, method, rpc, *args):
            assert rpc == "w_snapshot"
            return [ranks(self.replays, sum(n == 128 for n, _, _ in self.calls))]

        async def collective_rpc(self, method, args=()):
            if method == "w_profile_begin":
                label, _ = args
                assert len(json.loads((folder / "benchmark.json").read_bytes())["cases"]) == 14
                assert len((folder / "waves.jsonl").read_bytes().splitlines()) == 56
                events.append(label)
                if fail == "profiler":
                    raise RuntimeError("profile session unavailable")
                (folder / "traces" / label).mkdir(parents=True)
            return await super().collective_rpc(method, args)

        def shutdown(self):
            assert len({item[-1] for item in self.calls}) == len(self.calls)
            events.append("shutdown")

    def prepare(dest):
        manifest = dict(
            harness="test",
            product=ap.PREFILL_PIN,
            options=ap.phase3_options(),
            source_sha256=phase3.source_digest(repo),
        )
        measure.write(dest / "manifest.json", manifest)
        return manifest

    def supervise(cmd, dest, *, sample_s):
        assert sample_s == v3_memory.SAMPLE_S
        assert "W_ARM=rlt_tp8" in cmd and "W_PLAN=full" in cmd
        assert cmd[-1].endswith("/tools/experiments/glm54_w/bootstrap.py")
        (repo / "runtime").mkdir()
        (repo / "runtime/runtime_config.json").write_text("{}")
        return measure.main(), [64100] * 8

    def export(cid, dest, label):
        assert "release" in events
        events.append("export_" + label)
        if fail == "export" and label == "W1_ops":
            raise OSError("tool failed")
        return dict(status="EXPORTED")

    monkeypatch.chdir(repo)
    monkeypatch.setattr(phase3, "BASE", tmp_path)
    monkeypatch.setattr(phase3, "MOUNT", (tmp_path, tmp_path))
    monkeypatch.setattr(phase3, "prepare", prepare)
    monkeypatch.setattr(phase3, "RESERVE_GIB", 0)
    monkeypatch.setattr(profile_run, "RESERVE_GIB", 0)
    monkeypatch.setattr(profile_host, "export_one", export)
    monkeypatch.setattr(host, "container", lambda args: ("cid", "startup"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"pid"}, [3500] * 8))
    monkeypatch.setattr(host, "supervise", supervise)
    monkeypatch.setattr(
        host, "release", lambda *args: events.append("release") or ("PASS", [3500] * 8)
    )
    for key, value in dict(
        MODEL_DIR="model",
        W_ARM="rlt_tp8",
        W_PLAN="full",
        W_RUN=str(folder),
        RLT_SHAREGPT_PATH=str(tmp_path / "local.json"),
    ).items():
        monkeypatch.setenv(key, value)
    tokenizer = NS(encode=lambda text, **kw: [7, 42, 5])
    for key, value in {
        "vllm": NS(SamplingParams=NS),
        "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta")),
        "vllm.engine.arg_utils": NS(AsyncEngineArgs=NS),
        "vllm.tokenizers": NS(get_tokenizer=lambda *args, **kw: tokenizer),
        "vllm.v1.engine.async_llm": NS(AsyncLLM=Resident),
    }.items():
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(measure, "check_plugin", lambda arm: None)
    rows = [dict(conversations=[{"from": "human", "value": "private_input"}])] * 256
    monkeypatch.setattr(measure, "read_sharegpt", lambda *args: rows)
    rc = phase3.run(work, tmp_path / "local.json")
    assert rc == {None: 0, "profiler": 1, "export": 2}[fail]
    assert events.count("load") == 1 and events[-1] == "release"
    summary = json.loads((work / "run/summary.json").read_bytes())
    assert summary["status"] == "COLLECTED" and summary["source_unchanged"]
    assert summary["jobs"]["rlt_tp8"]["verified_graph_ranks"] == list(range(8))
    assert (work / "run/three-way.md").is_file()
    return work, events


@pytest.mark.parametrize("fail", [None, "profiler", "export"])
def test_profile_follows_all_waves(tmp_path, monkeypatch, fail):
    work, events = simulate(tmp_path, monkeypatch, fail)
    profile = json.loads((work / "run/profile.json").read_bytes())
    assert profile["status"] == ("EXPORTED" if not fail else "REVIEW")
    assert profile["post_export_release"] == "PASS"
    if fail != "profiler":
        labels = ["W1_ops", "W1_full", "W3_ops", "W3_full"]
        captures = profile["run"]["captures"]
        assert captures["W1_ops"]["prefill"] == {"prefill/128x1d0": [1] * 4}
        assert captures["W3_full"]["prefill"] == {}
        assert events == [
            "load",
            *labels,
            "shutdown",
            "release",
            *("export_" + k for k in labels),
            "release",
        ]
        assert len(profile["run"]["refill_diagnostic"]["by_index"]) == 32
    result = json.loads((work / "run/three-way.json").read_bytes())
    assert result["status"] == "PARTIAL" and len(result["metrics"]["optimized"]) == 14


def test_profile_peak_excludes_benchmark(tmp_path):
    assert v3_memory.profile_hbm(tmp_path)["sampled_peak_mib"] is None
    rows = [
        dict(profiling=False, hbm_mib=[65500] * 8),
        dict(profiling=True, hbm_mib=[64000] * 8),
        dict(profiling=True, hbm_mib=[63000, 65000] * 4),
    ]
    (tmp_path / "heartbeat.jsonl").write_text("\n".join(map(json.dumps, rows)))
    profile = v3_memory.profile_hbm(tmp_path)
    assert profile["sampled_min_free_mib"] == 536 and profile["samples"] == 2
    assert profile["sampled_peak_mib"] == [64000, 65000] * 4


def test_offline_three_way(tmp_path, monkeypatch):
    work, _ = simulate(tmp_path, monkeypatch)
    raw = (work / "run/rlt_tp8/waves.jsonl").read_bytes()
    for key, ref in historical.REFERENCES.items():
        monkeypatch.delenv(ref.variable, raising=False)
        root = tmp_path / ref.pattern.replace("*", "archive")
        arm = root / "run" / ref.arm
        arm.mkdir(parents=True)
        summary = json.loads((work / "run/summary.json").read_bytes())
        job = summary["jobs"].pop("rlt_tp8")
        job["arm"] = ref.arm
        summary.update(product_sha=ref.revision, jobs={ref.arm: job})
        if key == "native":
            summary["status"] = "STOPPED"
        else:
            (root / "exit.code").write_text("1")
        measure.write(arm.parent / "summary.json", summary)
        (arm / "waves.jsonl").write_bytes(raw)
        monkeypatch.setitem(
            historical.REFERENCES, key, replace(ref, digest=hashlib.sha256(raw).hexdigest())
        )
    assert historical.build(work)
    result = json.loads((work / "run/three-way.json").read_bytes())
    assert len(result["comparisons"]) == 3
    for pair in result["comparisons"].values():
        assert pair["counts"] == {"AT_OR_ABOVE_0.95": 14}
    assert "private_input" not in (work / "run/three-way.md").read_text()
    jobs, _ = historical.load_references(tmp_path)
    jobs["pr315"]["cases"][ap.W7]["work_hashes"][0] = "different"
    row = historical.compare(jobs)["pr315_vs_native"]["pairs"][ap.W7]
    assert row["screen"] == "DIAGNOSTIC" and row["gaps"] == ["work"]
    jobs["native"]["kv"]["kv_blocks"] -= 1
    assert historical.compare(jobs)["pr315_vs_native"]["counts"] == {"DIAGNOSTIC": 14}
    (tmp_path / "tp8-full.archive/run/native_tp8/waves.jsonl").write_bytes(raw + b" ")
    assert not historical.build(work)
    partial = json.loads((work / "run/three-way.json").read_bytes())
    assert list(partial["comparisons"]) == ["optimized_vs_pr315"]
    assert partial["sources"]["native"]["reason"] == "waves_digest"
