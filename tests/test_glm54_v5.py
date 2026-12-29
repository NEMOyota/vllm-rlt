"""CPU end-to-end tests for one-load capacity screening and partial archives."""

import asyncio
import json
import sys
from collections import Counter
from enum import Enum
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, capacity_replay, host, measure, plan
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import ablation_worker as worker
from tests.test_glm54_v2 import FakeEngine


def test_v5_capture_inventory_and_comparisons():
    assert ap.select("v5") == ["capacity"]
    assert ap.select("v5ref") == ["stock"]
    for topic in ap.V5:
        assert ap.sessions(topic) == {"resident": ap.TOPICS[topic].arms}
        opts = ap.engine_options(topic, "resident")
        assert opts["gpu_memory_utilization"] == 0.96 and opts["async_scheduling"]
        assert "num_gpu_blocks_override" not in opts and "kv_cache_memory_bytes" not in opts
        inventory = ap.layouts(topic, ap.TOPICS[topic].resident_start)
        assert len(inventory) == len(ap.phase3_layouts()) == 15
        assert opts["additional_config"].get("rlt_ascend_prefill_row_padding", False) is (
            topic == "capacity"
        )
        for arm in ap.TOPICS[topic].arms:
            assert set(ap.layouts(topic, arm)) <= set(inventory)
            assert set(ap.cases(topic, arm)) <= set(ap.CASES)
    assert ap.layouts("capacity", "mixed") == ap.layouts("capacity", "padded")
    assert set(ap.layouts("capacity", "mixed")) - set(ap.phase3_layouts()) == set(ap.capacity.HOT)
    assert list(ap.layouts("stock", "stock")) == ap.phase3_layouts()
    assert all(c.ignore_eos and c.width is None for c in ap.capacity.FIXED)
    assert not ap.CASES[ap.W6].ignore_eos


def test_replay_does_not_invent_lengths_or_count_other_stages():
    rows = [
        [1, 7, 14, 14, "row_split", [2, 1, 1, 1]],
        [1, 7, 18, 18, "row_split", [0, 1, 1, 1]],
        [2, 7, 18, 12, "row_split", [1] * 4],
        [1, 7, 1, 1, "short_query", [1] * 4],
    ]
    feedback = dict(cases={ap.W6: dict(top_shapes=rows), "Join": dict(top_shapes=rows)})
    counts, scope = capacity_replay.histogram(feedback)
    assert counts == {(ap.W6, 7, 14): 2} and scope == "reported_shapes"
    info = {
        "shape/prelude/row_split/7/14/1/-": 2,
        "shape/core1/row_split/7/14/1/-": 3,
        "shape/prelude/row_split/7/9,5/2/-": 2,
        "shape/prelude/continuation/7/14/0/-": 3,
    }
    full = dict(active=dict(cases={ap.W6: dict(counts=info)}))
    assert capacity_replay.histogram(full) == (counts, "local_histogram")


def test_row_replay_and_adjacent_core_observer(monkeypatch):
    module = NS(_direct_group_ineligibility_reason=lambda _: None)
    monkeypatch.setitem(sys.modules, "vllm_rlt.worker.input_batch", module)
    counts = Counter()
    runner = NS(_execute_loop_group=lambda step: 7)
    worker._observe_groups(runner, "capacity", counts)
    spans = [NS(prefill=True, token_start=0, token_count=128)] * 3
    step = NS(
        is_uniform_decode=False,
        op=NS(value="prelude"),
        ordered_spans=None,
        spans=spans,
        prefill_bucket=NS(tokens=512, requests=4, decodes=0),
        cudagraph_manager=NS(),
    )
    assert runner._execute_loop_group(step) == 7
    assert counts["shape/prelude/row_padded/0/128,128,128/3/512x4d0"] == 1
    step.is_uniform_decode, step.op.value = True, "core"
    step.prepared_batch = NS(row_keys=(("a", 1, 2, 1, False),))
    for depth in (0, 1, 1, 0, 1):
        step.spans = [NS(depth=depth)]
        if depth == 1 and counts["core1/decode"] == 2:
            step.prepared_batch = NS(row_keys=tuple(list(step.prepared_batch.row_keys)))
        runner._execute_loop_group(step)
    assert [counts["core1/" + k] for k in ("decode", "equal_rows", "reused_keys")] == [3, 2, 1]
    assert counts["route_gap"] == 0


class CapacityEngine(FakeEngine):
    """Model only the queue API and counters. Actual routing is tested in prefill_cpu.py."""

    async def collective_rpc(self, method, args):
        rows = await super().collective_rpc(method, args)
        layouts = ap.layouts(self.topic, self.arm)
        for row in rows:
            if method == "w_begin_arm":
                row["allowed"] = dict(
                    layouts=[list(r[:3]) for r in layouts],
                    limits=[r[3] if len(r) > 3 else r[0] - r[2] for r in layouts],
                    row_padding=ap.row_padding(self.topic, self.arm),
                )
                if self.topic in ap.PIECEWISE_TOPICS:
                    row["allowed"].update(
                        piecewise_sizes=list(ap.pw_sizes(self.topic, self.arm)),
                        breaks_segments={k: [2, 3] for k in ap.piecewise_inventory(self.topic)},
                    )
                    if self.topic in ("pw_mix", "pw_budget"):
                        row["allowed"]["piecewise_scope"] = ap.pw_scope(self.topic, self.arm)
                if self.topic == "pure":
                    row["allowed"]["multi_padding"] = self.arm == "padded"
            else:
                if self.topic in ap.PIECEWISE_TOPICS:
                    row["free_mib"] = 900 - row["rank"]
                row["policy"] = dict(policy="fcfs", prefer_running_core=True)
                row["layouts"] = [[*r[:3], r[3] if len(r) > 3 else None] for r in layouts]
        return rows

    def shape(self, target, queries, decodes=0):
        size, rows, d = target
        assert d == decodes
        padding = size - sum(queries) - d
        visible = {r[:3] for r in ap.layouts(self.topic, self.arm)}
        dummy = rows > len(queries) + d
        hit = target in visible and (not dummy or self.arm == "padded")
        if self.topic == "pure" and self.arm == "packed" and rows > 1 and padding:
            hit = False
        reason = "row_padded" if dummy else ("padded" if padding else "exact")
        bucket = ap.layout_key(target)
        if self.topic in ap.SPLIT_TOPICS and rows == 0:
            bucket, reason = ap.piecewise_key(size), "piecewise"
            hit = size in ap.PIECEWISE_MASKS[self.arm]
        for stage in measure.STAGES:
            suffix = bucket.split("/")[1] if hit else "-"
            path = reason if hit else "row_split"
            lengths = ",".join(map(str, queries))
            self.counts[f"shape/{stage}/{path}/{d}/{lengths}/{len(queries)}/{suffix}"] += 1
            if hit:
                self.counts[bucket + "/" + stage] += 1
        if hit:
            self.counts[bucket + "/live"] += size - padding
            self.counts[bucket + "/padding"] += padding

    def split_prompt(self, length, d, limit=ap.PW_BUDGET):
        # Synthetic observations only. The product/scheduler test validates the real split.
        budget = limit - d
        for offset in range(0, length, budget):
            n = min(budget, length - offset)
            tail = bool(offset and n == 1)
            width = next((w for w in ap.pw_sizes(self.topic, self.arm) if w >= n + d), None)
            hit = (
                width is not None
                and (not d or self.arm != "prefill")
                and (not tail or self.arm == "mixed_with_tails")
            )
            path = "piecewise" if hit else "row_split"
            bucket = f"{width}xPW" if hit else "-"
            for stage in measure.STAGES:
                name = f"shape/{stage}/{path}/{d}/{n}/{int(offset == 0)}/{bucket}"
                self.counts[name + ("/tail" if tail else "")] += 1
                if hit:
                    self.counts[f"prefill/{bucket}/{stage}"] += 1
            if hit:
                self.counts[f"prefill/{bucket}/live"] += n + d
                self.counts[f"prefill/{bucket}/padding"] += width - n - d

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        stream = await super().add_request(request_id, prompt, params, data_parallel_rank)
        key = next(k for k in ap.cases(self.topic, self.arm) if k in request_id)
        if len(self.seeds) == 1:
            self.pending = []
        self.pending.append(len(prompt["prompt_token_ids"]))
        case = ap.CASES[key]
        if len(self.seeds) == case.requests - ap.followers(case):
            if case in (ap.PW_CHUNK, ap.PW_TAIL):
                self.split_prompt(self.pending[0], 0)
            elif case in ap.SPLIT_PROBES:
                self.shape((case.width, 0, 0), self.pending)
            elif ap.followers(case):
                self.shape((sum(self.pending), len(self.pending), 0), self.pending)
            else:
                self.shape(ap.target_layout(key), self.pending)
        return stream

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        n = len(prompt["prompt_token_ids"])
        if self.topic == "pw_mix" and any(c.key in request_id for c in ap.PW_JOINS):
            self.split_prompt(n, len(self.seeds))
            async for event in super().generate(prompt, params, request_id, data_parallel_rank):
                yield event
            return
        if self.topic in ("pure", *ap.PIECEWISE_TOPICS):
            target = next(
                (row for row in ap.pure_plan.SINGLE if n <= row[0] <= (n + 127) // 128 * 128),
                (n, 1, 0),
            )
            self.shape(target, [n])
            async for event in super().generate(prompt, params, request_id, data_parallel_rank):
                yield event
            return
        key = next(k for k in ap.cases(self.topic, self.arm) if k in request_id)
        if ap.followers(ap.CASES[key]):
            self.shape(ap.target_layout(key), [n], len(self.seeds))
        else:
            self.shape((128, 1, 0), [n])
        async for event in super().generate(prompt, params, request_id, data_parallel_rank):
            yield event


@pytest.mark.parametrize(
    "topic,waves",
    [
        ("capacity", 1),
        ("capacity", 3),
        ("stock", 1),
        ("pure", 1),
        ("pure", 3),
        ("piecewise", 1),
        ("piecewise", 3),
        ("pw_profile", 1),
        ("pw_mix", 1),
        ("pw_mix", 3),
    ],
)
def test_timed_experiment_and_salvage(monkeypatch, tmp_path, topic, waves):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, utilization=0.96):
        return dict(
            sizes=plan.SIZES,
            utilization=utilization,
            kv_blocks=1039,
            kv_tokens=65503,
            async_scheduling=True,
        ), [59600] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 1024, 4096)}
    prompts[None] = [[i] * 128 for i in range(256)]
    dest = tmp_path / topic
    folder = dest / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = CapacityEngine(topic, folder)
    spec = dict(topic=topic, arm="resident", waves=waves, sha=ap.PINS[topic])
    info = dict(**spec, corpus=dict(rows=256), warnings=[], engine_loads=1, release="PASS", exit=0)
    asyncio.run(
        asyncio.wait_for(
            run.resident_suite(engine, folder, spec, prompts, info, lambda stage: None), timeout=40
        )
    )
    info["status"] = "COLLECTED"
    jobs = dict(resident=info)
    ablate.save(dest, jobs)
    feedback = (dest / "feedback.json").read_bytes()
    assert len(feedback) < host.FEEDBACK_LIMIT
    out = json.loads(feedback)
    assert out["status"] == "COLLECTED", out.get("error", info["warnings"])
    assert len(out["pairs"]) == len(ap.TOPICS[topic].arms) - 1
    assert not engine.paused and out["session"]["engine_loads"] == 1
    if topic == "pw_profile":
        assert out["labels"] == {"A": "control", "B": "wide"}
        assert set(out["pw_enabled"]) == {"control", "wide"}
        for case in ap.PROFILE_PROBES:
            assert out["pairs"][0]["cases"][case.key]["status"] == "MATCHED"
            assert out["arms"]["control"]["cases"][case.key]["eager_groups"] == [1] * 4
            after = out["arms"]["wide"]["cases"][case.key]
            assert after["added_hits"] == [1] * 4
            assert after["pw_live_padding"] == [case.width, 0]
        return
    if topic == "pw_mix":
        assert out["labels"] == dict(zip("ABC", ap.PW_SCOPES))
        first, second = out["pairs"]
        for case in (*ap.PW_JOINS, ap.PW_TAIL):
            pair = second if case in (ap.PW_TAIL, ap.PW_LATE_TAIL) else first
            point = pair["cases"][case.key]
            assert point["status"] == "MATCHED" and not point["same_outputs"]
            assert point["probe"]["status"] == "CROSS_DRIFT"
            if ap.followers(case):
                assert point["arrival_ratio"] > 0
        assert first["cases"][ap.PW_CHUNK.key]["notes"] == ["no_new_replay"]
        assert second["cases"][ap.W2]["notes"] == ["no_new_replay"]
        last = out["arms"]["mixed_with_tails"]["cases"]
        tail = last[ap.PW_LATE_TAIL.key]
        assert tail["post_wave_min_mib"] == 893
        assert tail["added_hits"] == [waves] * 4
        assert tail["pw_groups"]["mixed_tail"] == [[waves] * 4] * 2
        assert tail["pw_by_size"]["128"] == [[waves] * 4, waves, 7 * waves, 120 * waves]
        assert last[ap.PW_TAIL.key]["pw_by_size"]["128"][-1] == 127 * waves
        assert last[ap.PW_TAIL.key]["prelude"][4:6] == [waves, 2049 * waves]
        info["results"]["mixed"]["switch"]["allowed"]["piecewise_scope"] = "prefill"
        bad = report.summarize(topic, jobs)
        assert "piecewise_scope" in bad["pairs"][0]["cases"][ap.W2]["notes"]
        return
    if topic == "piecewise":
        assert out["labels"] == {"A": "control", "B": "active", "C": "wide"}
        assert out["pw_enabled"]["active"] == [128, 256, 512, 1024]
        assert out["pw_enabled"]["wide"] == [128, 256, 512, 1024, 2048]
        first, second = out["pairs"]
        assert set(second["cases"]) == {ap.SPLIT_MAX.key, ap.W2, "ShareNext-C8-N64"}
        assert ap.SPLIT_MAX.key not in first["cases"]
        reference = out["arms"]["active"]["cases"][ap.SPLIT_MAX.key]
        assert reference["eager_groups"] == [waves] * 4
        assert reference["added_hits"] == [0] * 4
        for probe, lengths in ap.PIECEWISE_PROBES.items():
            key = probe.key
            pair = second if probe == ap.SPLIT_MAX else first
            paired = pair["cases"]
            active = out["arms"][pair["b"]]["cases"][key]
            assert active["added_hits"] == [waves] * 4 and not any(active["full_hits"])
            assert active["pw_live_padding"] == [
                sum(lengths) * waves,
                (probe.width - sum(lengths)) * waves,
            ]
            buckets = active["pw_by_size"]
            assert set(buckets) == {str(probe.width)}
            selected = buckets[str(probe.width)]
            assert selected["hits"] == [waves] * 4 and selected["group_pct"] == [100] * 4
            assert selected["request_pct"] == selected["token_pct"] == 100
            assert selected["post_wave_min_mib"] == 893
            assert selected["live"] + selected["pad"] == probe.width * waves
            assert active["hit_waves"] == waves
            assert active["replay_pct"] == [100] * 4 and not any(active["eager_groups"])
            assert paired[key]["status"] == "MATCHED" and paired[key]["same_outputs"] is False
            assert paired[key]["probe"]["status"] == "CROSS_DRIFT"
        for pair in (first, second):
            assert pair["cases"][ap.W2]["notes"] == ["no_new_replay"]
            point = out["arms"][pair["b"]]["cases"][ap.W2]
            assert set(point["pw_by_size"]) == {"128", "256", "512", "1024", "2048"}
        # A different bucket in a single measured wave must not pass the isolation check.
        wave = info["results"]["active"]["cases"][ap.SPLIT.key]["waves"][0]
        wave["dispatch"] = {k.replace("128xPW", "256xPW"): n for k, n in wave["dispatch"].items()}
        refreshed = report.summarize(topic, jobs)
        assert "split_not_isolated" in refreshed["pairs"][0]["cases"][ap.SPLIT.key]["notes"]
        info["results"]["active"]["switch"]["allowed"]["piecewise_sizes"] = []
        del info["results"]["active"]["cases"][ap.W2]
        salvaged = report.summarize(topic, jobs)
        assert salvaged["status"] == "REVIEW"
        points = salvaged["pairs"][0]["cases"]
        assert "piecewise_mask" in points[ap.SPLIT.key]["notes"]
        assert points[ap.W2]["status"] == "REVIEW"
        return
    if topic == "pure":
        assert out["labels"] == dict(zip("ABCD", ap.pure_plan.ARMS))
        first, packed, padded = out["pairs"]
        assert not first["boundaries"]["missing_or_invalid"]
        assert len(first["boundaries"]["different_outputs"]) == len(ap.bounds("pure", "off"))
        assert first["cases"][ap.W1]["status"] == "MATCHED"
        # This stub submits all natural requests one at a time. No packed hits.
        for pair, probes in ((packed, ap.pure_plan.EXACT), (padded, ap.pure_plan.PADDED)):
            assert pair["cases"][ap.W2]["notes"] == ["no_new_replay"]
            for case in probes:
                row = pair["cases"][case.key]
                assert row["status"] == "MATCHED" and row["same_outputs"] is False
                assert row["probe"]["status"] == "CROSS_DRIFT"
        points = out["arms"]["padded"]["cases"]
        assert points["Rows-C5-N5"]["multi"] == [0, 0, waves, 0, 0]
        assert points["Tail-C4-N4"]["multi"] == [0, waves, 0, 0, 0]
        assert points["Tail-C4-N4"]["added_hits"] == [waves] * 4
        del info["results"]["single"]["cases"][ap.W1]
        salvaged = report.summarize(topic, jobs)
        assert salvaged["status"] == "REVIEW"
        assert salvaged["pairs"][-1]["cases"]["Tail-C4-N4"]["status"] == "MATCHED"
        return
    if topic == "stock":
        assert out["pairs"][0]["cases"][ap.W2]["notes"] == ["no_new_replay"]
        return
    first, packed, common, mixed, padded = out["pairs"]
    assert first["cases"][ap.W1]["status"] == "MATCHED"
    assert common["cases"][ap.W2]["status"] == "DIAGNOSTIC"
    assert packed["cases"][ap.PACKED[0].key]["probe"]["status"] == "CROSS_DRIFT"
    for pair, cases in [(mixed, ap.capacity.FOLLOWERS), (padded, ap.capacity.FILL)]:
        for case in cases:
            row = pair["cases"][case.key]
            assert row["status"] == "MATCHED" and row["same_outputs"] is False
            assert row["probe"]["status"] == "CROSS_DRIFT"
            if ap.followers(case):
                assert row["arrival_ratio"] > 0
    trial = ap.capacity.FOLLOWERS[0].key
    assert out["arms"]["mixed"]["cases"][trial]["hot"]["31x8d7"] == [waves] * 4
    # Deliberately force compact mode. Do not drop W2 timing or modify source data.
    before = info["results"]["mixed"]["switch"]["allowed"]
    huge = report.summarize(topic, jobs)
    huge["arms"]["single"]["cases"][ap.W2]["miss"] = {"test": "x" * host.FEEDBACK_LIMIT}
    compact = json.loads(ablate.feedback_text(huge))
    assert compact["arms"]["single"]["cases"][ap.W2]["cohorts"]
    assert info["results"]["mixed"]["switch"]["allowed"] == before
    arm = info["results"]["mixed"]
    arm["cases"][ap.W6]["work"][0] = "different"
    arm["cases"][ap.W7]["counts"]["route_gap"] = 1
    del arm["cases"][ap.W2]
    repaired = report.summarize(topic, jobs)
    assert repaired["status"] == "REVIEW"
    diag = repaired["pairs"][3]["cases"]
    assert "unequal_output_work" in diag[ap.W6]["notes"]
    assert "route_gap" in diag[ap.W7]["notes"]
    assert diag[ap.W2]["status"] == "REVIEW"
    assert repaired["pairs"][4]["cases"][ap.capacity.RAGGED.key]["status"] == "MATCHED"


def test_piecewise_only_changes_fallback_and_counts_live_rows():
    from experiments.glm54_w import route_report

    assert ap.select("v7") == ["piecewise"]
    assert ap.sessions("piecewise") == {"resident": ("control", "active", "wide")}
    with pytest.raises(ValueError, match="shared capture"):
        ap.sessions("piecewise", isolated=True)
    opts = [ap.engine_options("piecewise", a) for a in ("resident", "control", "active", "wide")]
    assert opts[0] == opts[1] == opts[2] == opts[3]
    assert opts[0]["additional_config"]["rlt_ascend_piecewise_sizes"] == [128, 256, 512, 1024, 2048]
    assert [len(p) for p in ap.batch(ap.SPLIT_MAX, {128: [[i] * 128 for i in range(16)]})] == [
        128
    ] * 16
    prompts = {128: [[i] * 128 for i in range(3)]}
    assert ap.batch(ap.SPLIT, prompts) == ap.batch(ap.REVERSE_SPLIT, prompts)[::-1]

    class Op(Enum):
        PRELUDE = "prelude"
        CORE = "core"
        CODA = "coda"

    entries = {}
    counts = Counter()
    for stage in measure.STAGES:
        op = Op(stage.rstrip("01"))
        depth = int(stage.endswith("1"))
        spans = tuple(NS(prefill=True, depth=depth, token_count=n, token_start=0) for n in (43, 73))
        step = NS(
            op=op,
            prefill_bucket=None,
            num_tokens_after_padding=128,
            cudagraph_mode_override=NS(name="PIECEWISE"),
        )
        worker._prefill_route(step, spans, counts, detail=True)
        entries[op, depth, 128] = NS(replays=1, live_rows=116)
    manager = NS(stage_graphs={}, piecewise_graphs=entries, stage_replay_stats=lambda **k: [])
    counts.update(worker._graph_counts(manager, "piecewise"))
    result = route_report._coverage(counts, [], 2, 116)
    assert not result["issues"] and result["reasons"] == {"piecewise": [1] * 4}
    assert result["coverage"]["prelude"]["pad_tokens"] == 12
    counts["prefill/128xPW/core1"] -= 1
    assert "replay_mismatch" in route_report._coverage(counts, [], 2, 116)["issues"]


def test_piecewise_partial_coverage_counts_full_and_eager_in_denominator(tmp_path):
    from experiments.glm54_w import capacity_report

    engine = CapacityEngine("piecewise", tmp_path)
    engine.arm = "active"
    engine.shape((128, 0, 0), [43, 73])
    engine.shape((256, 0, 0), [83, 101])
    engine.shape((128, 1, 0), [128])  # FULL
    engine.shape((2048, 16, 0), [128] * 16)  # Eager
    wave = dict(
        tokens=64, intervals={}, preemptions=0, dispatch=engine.counts, post_wave_free_mib=810
    )
    data = dict(counts=engine.counts, requests=21, input_tokens=2476, median={}, waves=[wave])
    job = dict(topic=engine.topic, arm=engine.arm, layouts=[], cases={ap.W2: data})
    point = capacity_report._point(job, ap.W2)
    assert not point["issues"]
    assert point["replay_pct"] == [75.0] * 4
    assert point["full_hits"] == point["eager_groups"] == [1] * 4
    for width, live in ((128, 116), (256, 184)):
        bucket = point["pw_by_size"][str(width)]
        assert bucket["group_pct"] == [25.0] * 4
        assert bucket["request_pct"] == 9.52
        assert bucket["token_pct"] == round(100 * live / 2476, 2)
        assert bucket["pad"] == width - live
        assert bucket["post_wave_min_mib"] == 810
    assert point["pw_by_size"]["1024"]["post_wave_min_mib"] is None

    # The wide arm must not attribute replays inherited from B to the fifth bucket.
    job["arm"] = "wide"
    point = capacity_report._point(job, ap.W2)
    assert not point["issues"] and point["added_hits"] == [0] * 4
    assert point["hit_waves"] == 0 and point["full_hits"] == [1] * 4
    assert point["replay_pct"] == [75.0] * 4


def test_wide_prefill_coverage_with_w2_batch_shapes(tmp_path):
    from experiments.glm54_w import capacity_report

    engine = CapacityEngine("piecewise", tmp_path)
    engine.arm = "wide"
    engine.shape((128, 1, 0), [128])
    for _ in range(3):
        engine.shape((2048, 0, 0), [128] * 16)
    engine.shape((1921, 16, 1), [128] * 15, decodes=1)
    wave = dict(tokens=8192, intervals={}, preemptions=0, dispatch=engine.counts)
    data = dict(counts=engine.counts, requests=64, input_tokens=8192, median={}, waves=[wave])
    job = dict(topic=engine.topic, arm=engine.arm, layouts=[], cases={ap.W2: data})
    point = capacity_report._point(job, ap.W2)
    assert not point["issues"] and point["hit_waves"] == 1
    assert point["added_hits"] == [3] * 4
    assert point["full_hits"] == point["eager_groups"] == [1] * 4
    assert point["replay_pct"] == [80.0] * 4
    bucket = point["pw_by_size"]["2048"]
    assert bucket["requests"] == 48 and bucket["live"] == 6144 and bucket["pad"] == 0
    assert bucket["request_pct"] == bucket["token_pct"] == 75.0
    assert bucket["group_pct"] == [60.0] * 4
    assert bucket["post_wave_min_mib"] is None
