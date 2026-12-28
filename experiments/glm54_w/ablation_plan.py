"""One factor at a time, using real product revisions and the Phase 3 driver."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import plan

BASE = "ff603f6c2123d5387f6e14b6010ab8d30f72731d"
PREPARED_BASE = "d7dbcb8fdb0a3725629c2bd41457dd19c24541eb"  # promotion without counters
PINS = {
    "fcfs": BASE,
    "short": "62f0b7d7fce9ba4e091e5904633e6534cfe50b78",
    "long": "be7a5f1cb832dde5ba74097a390c1637be3baede",
    "chunk": "b60b2466bc7bd45ea4a025822d2422bcd62273b4",
    "prepared": "d97823eadf157e73ed070a9c08adb11c2f4d07bc",
    "anchors": "c11742c2125f4874f4e7de233c4924b1eb559af9",
    "hidden": "5a692c41697f7a2b7022b09f57010e8db9335576",
    "buckets": "99996b31700e6b6d4d0329ddb6b576f4371ec141",
    "moe": "9393308d3610087211088d12ac595bfc3e781063",
    "cdb": "769fd3d6e46d733f437b5f63b6931407e2b8fc93",
}
W1 = "W1-C1-N8"
W2 = "W2-C32-N64"
W3 = "W3-C1-N8"
REFILL = "W3-C16-N32"
W4 = "W4-C32-N64"
W5 = "W5-C8-N32"
W7 = "W7-C32-N64"
MIX = plan.Case("Mixed", 4096, 128, 16, 32)
CASES = {c.key: c for c in (*plan.REQUIRED, MIX)}
BOUNDS = {
    "short": (25, 64, 65, 127, 128, 129, 255, 256, 257, 25),
    "long": (2047, 2048, 2049, 4095, 4096, 4097, 4096),
}


@dataclass(frozen=True)
class Experiment:
    group: str
    priority: str
    cases: tuple[str, ...]
    arms: tuple[str, ...] = ("control", "active")
    # Optional startup configuration covering every arm in one engine.
    resident_start: str | None = None


TOPICS = {
    "fcfs": Experiment("pr1", "P0", (REFILL, W4), resident_start="control"),
    "chunk": Experiment("pr1", "P1", (MIX.key, REFILL, W4)),
    "short": Experiment("pr2", "P0", (W1, W2), resident_start="active"),
    "long": Experiment(
        "pr2",
        "P0",
        (W3, REFILL, W4),
        ("control", "first", "continuation"),
        resident_start="continuation",
    ),
    "prepared": Experiment("pr3", "P1", (W1, W2)),
    "anchors": Experiment("pr3", "P1", (W1, W2), ("poison", "control", "active")),
    "hidden": Experiment("pr3", "P1", (W1, W2)),
    "buckets": Experiment("pr4", "P1", (W2, W7)),
    "moe": Experiment("pr4", "P2", (W2, W5)),
    "cdb": Experiment("pr4", "P2", (), ("synthetic",)),
}
GROUPS = tuple(dict.fromkeys(v.group for v in TOPICS.values()))
P0 = ("fcfs", "short", "long")


def select(target):
    if target == "p0":
        return list(P0)
    if target in TOPICS:
        return [target]
    if target in GROUPS:
        return [t for t, exp in TOPICS.items() if exp.group == target]
    raise ValueError(target)


def revision(topic, arm):
    if arm not in TOPICS[topic].arms:
        raise ValueError((topic, arm))
    if arm == "control":
        return {"prepared": BASE, "anchors": PREPARED_BASE}.get(topic, PINS[topic])
    return PINS[topic]


def sessions(topic, isolated=False):
    """Map each engine directory to the logical measurements it owns."""
    exp = TOPICS[topic]
    if isolated or exp.resident_start is None:
        return {a: (a,) for a in exp.arms}
    if exp.resident_start not in exp.arms or len({revision(topic, a) for a in exp.arms}) != 1:
        raise ValueError(f"Incompatible resident arms for {topic}")
    return {"resident": exp.arms}


def describe(topic, isolated=False):
    exp = TOPICS[topic]
    return dict(
        topic=topic,
        **asdict(exp),
        pins={a: revision(topic, a) for a in exp.arms},
        sessions=sessions(topic, isolated),
    )


def engine_options(topic, arm, sizes=None):
    resident = arm == "resident"
    if resident:
        arm = TOPICS[topic].resident_start
    if arm in ("poison", "synthetic") or arm not in TOPICS[topic].arms:
        raise ValueError("unknown engine arm")
    active = arm != "control"
    opts = plan.options("rlt_tp8")
    opts["worker_extension_cls"] = "experiments.glm54_w.ablation_worker.AblationWorker"
    extra = {}
    if topic == "fcfs":
        cls = "Resident" if resident else ("RunningFirst" if active else "Reference")
        opts["scheduler_cls"] = "experiments.glm54_w.ablation_scheduler." + cls
    elif topic == "chunk" and active:
        opts["scheduler_cls"] = "vllm_rlt.models.glm_loop.chunk_scheduler.GlmChunkScheduler"
    elif topic == "short" and active:
        extra["rlt_ascend_prefill_buckets"] = [64, 128, 256]
    elif topic == "long" and active:
        extra["rlt_ascend_prefill_tokens"] = 2048
        if arm == "continuation":
            extra["rlt_ascend_prefill_chunks"] = [[2048, 2048]]
    elif topic == "hidden" and active:
        extra["rlt_ascend_link_stages"] = True
    elif topic == "moe":
        extra["multistream_overlap_shared_expert"] = active
    if topic == "buckets" and active:
        if not valid_sizes(sizes):
            raise ValueError("missing or invalid calibration")
        opts["compilation_config"]["decode_cudagraph_capture_request_sizes"] = sizes
    elif sizes is not None:
        raise ValueError("only calibrated decode accepts custom sizes")
    opts["additional_config"] = extra
    return opts


def valid_sizes(sizes):
    return (
        isinstance(sizes, list)
        and len(sizes) == len(plan.SIZES)
        and all(type(s) is int for s in sizes)
        and sizes[0] == plan.SIZES[0]
        and sizes[-1] == plan.SIZES[-1]
        and sizes == sorted(set(sizes))
    )


def batch(case, prompts):
    if case == MIX:
        widths = (128, 4096, 64, 2048)
        return [p[: widths[i % len(widths)]] for i, p in enumerate(prompts[4096][: case.requests])]
    return prompts[case.width][: case.requests]
