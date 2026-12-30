"""One factor at a time, using real product revisions and the Phase 3 driver."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import capacity_plan as capacity
from . import plan, pure_plan

BASE = "ff603f6c2123d5387f6e14b6010ab8d30f72731d"
PREPARED_BASE = "d7dbcb8fdb0a3725629c2bd41457dd19c24541eb"  # promotion without counters
PREFILL_PIN = "d4d51abacbaaa78a9c157946c9fb8c6a2a4927e5"
CAPACITY_PIN = "fe691523a079801db5e0592e73b0ecb603d86ade"
V7_PIN = "7d593debd5ec60c11b1b6e350e1b8f07e9601fc9"
V8_PIN = "e33579631284d512e462ed54391d3a551ac14890"
P10_PIN = "114bbcb6d3e6c308d9e8e41aa71187a642129b5b"
P11_PIN = "2bbb58310fc8a9d37903711d7f3384216979d20b"  # PR1 A, shared with 113
P13_PIN = "8370189ed6d143ac2cf9977283e7f6b33a754049"
P15_PIN = "d05e5d0cc5ecaa027ba97d3306ebad0cda485f4f"
MOE_TOPICS = ("p13", "p15")


@dataclass(frozen=True)
class MoEArm:
    treatment: str
    hccl: tuple[str, int]


# Process-group buffers and shared-expert streams are bound before graph capture.
P15_ARMS = {
    "A": MoEArm("control", ("AIV", 1024)),
    "B": MoEArm("shared", ("AIV", 1024)),
    "C": MoEArm("control", ("AIV", 512)),
    "D": MoEArm("shared", ("AIV", 512)),
}
# Each factor at both levels of the other, then the combined change.
P15_PAIRS = (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"))
PINS = {
    "p15": P15_PIN,
    "p13": P13_PIN,
    "p12": P11_PIN,
    "p11": P11_PIN,
    "adaptive": P10_PIN,
    "pw_budget": V8_PIN,
    "pw_mix": V8_PIN,
    "piecewise": V7_PIN,
    "pw_profile": V7_PIN,
    "reuse": "02b026ec9c175d472964f48b24db1ebc17f1d39e",
    "pure": "8bae4b8cc0a1d09eb21740e65b158189485bbf94",
    "capacity": CAPACITY_PIN,
    "stock": CAPACITY_PIN,
    "routes": PREFILL_PIN,
    "prompt": PREFILL_PIN,
    "overlap": PREFILL_PIN,
    "batch": "d09b3bb24c143b05eeaff51f1cb43ebec7585610",
    "mixed": "d09b3bb24c143b05eeaff51f1cb43ebec7585610",
    "stream": "4e7025e03b6762b008ae35c3c18c0f5107f6ef5b",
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
W6 = "W6-C8-N64"
W7 = "W7-C32-N64"
MIX = plan.Case("Mixed", 4096, 128, 16, 32)
SINGLE = (plan.Case("Single512", 512, 16, 1, 8), plan.Case("Single1024", 1024, 16, 1, 8))
PACKED = tuple(plan.Case("Packed", 128, 16, n, n) for n in (4, 8))
RAGGED = plan.Case("Ragged", 512, 16, 4, 4)
# One stream group starts together. The last request arrives during decode.
OVERLAP = tuple(plan.Case("Overlap", 128, 32, n + 1, n + 1) for n in (1, 4, 8))
PACKED_PROBES = tuple(plan.Case("Packed", 128, 16, n, n) for n in (2, 4, 8, 16))
STREAMS = (1, 2, 3, 4, 8)
FOLLOWERS = tuple(plan.Case("Overlap", 128, 32, d + 1, d + 1) for d in STREAMS)
PADDED = plan.Case("Padded", 127, 32, 5, 5)
WIDER = plan.Case("Wider", 256, 32, 5, 5)
PAIR = plan.Case("Pair", 128, 32, 6, 6)
ARRIVALS = (*FOLLOWERS, PADDED, WIDER, PAIR)
CASES = {c.key: c for c in (*plan.REQUIRED, MIX, *SINGLE, *PACKED_PROBES, RAGGED, *ARRIVALS)}
# Probe widths are the intended compute capacities. Real dispatch is verified per stage.
PIECEWISE_SIZES = (128, 256, 512, 1024, 2048)
PIECEWISE_MASKS = {
    "control": (),
    "active": PIECEWISE_SIZES[:-1],
    "wide": PIECEWISE_SIZES,
}
PIECEWISE_TRAFFIC = (W2, pure_plan.SHARE[0].key)
SPLIT_TOPICS = ("piecewise", "pw_profile")
WINDOW_TOPICS = ("p11", "p12")
BUDGET_TOPICS = ("pw_budget", "adaptive", *WINDOW_TOPICS)
MIXED_PW_TOPICS = ("pw_mix", *BUDGET_TOPICS)
PIECEWISE_TOPICS = (*SPLIT_TOPICS, *MIXED_PW_TOPICS)
PW_SCOPES = ("prefill", "mixed", "mixed_with_tails")


def capture_sizes(topic):
    """The captured inventory is fixed before the first resident arm."""
    if topic in WINDOW_TOPICS:
        return tuple(sorted({n for spec in WINDOW_ARMS[topic].values() for n in spec.widths}))
    return (
        PIECEWISE_MASKS["active"]
        if topic in ("pw_mix", "adaptive", *MOE_TOPICS)
        else PIECEWISE_SIZES
    )


def pw_sizes(topic, arm):
    if topic in WINDOW_TOPICS:
        return WINDOW_ARMS[topic][arm].widths
    if topic == "pw_budget":
        return tuple(n for n in capture_sizes(topic) if n <= BUDGET_ARMS[arm].max_graph)
    return capture_sizes(topic) if topic in MIXED_PW_TOPICS else PIECEWISE_MASKS[arm]


def pw_scope(topic, arm):
    if topic in BUDGET_TOPICS:
        return "mixed_with_tails"
    return arm if topic == "pw_mix" else "prefill"


# V8 varies eligibility, never the captured shapes. Keep continuations
# separate from delayed prompts and account for the real scheduler splits.
PW_BUDGET = plan.options("rlt_tp8")["max_num_batched_tokens"]
# Leave room for decode rows even if they take slots from the first chunk.
PW_SUFFIX = 3 * max(capture_sizes("pw_mix")) // 4
PW_CHUNK = plan.Case("Chunk", PW_BUDGET + PW_SUFFIX, 16, 1, 1)
PW_TAIL = plan.Case("Tail", PW_BUDGET + 1, 16, 1, 1)
PW_LATE_C = 8
PW_LATE_CHUNK = plan.Case("LateChunk", PW_CHUNK.width, 32, PW_LATE_C, PW_LATE_C)
# One Decode row per starter leaves the rest of the step for the late prompt.
PW_LATE_TAIL = plan.Case("LateTail", PW_BUDGET - (PW_LATE_C - 1) + 1, 32, PW_LATE_C, PW_LATE_C)
PW_JOINS = (
    *(plan.Case("Late128", 128, 32, n, n) for n in (8, 32)),
    PW_LATE_CHUNK,
    PW_LATE_TAIL,
)
PW_PROBES = (PW_CHUNK, PW_TAIL, *PW_JOINS)
PW_TRAFFIC = (W2, *(c.key for c in pure_plan.SHARE))
CASES.update({c.key: c for c in PW_PROBES})


@dataclass(frozen=True)
class BudgetArm:
    scheduled_tokens: int
    max_graph: int


# Capture the union once. Only the live dispatch mask and admission budget change.
V8_MAX = max(capture_sizes("pw_mix"))
BUDGET_ARMS = {
    "baseline": BudgetArm(PW_BUDGET, V8_MAX),
    "wide": BudgetArm(PW_BUDGET, PW_BUDGET),
    "chunked": BudgetArm(V8_MAX, V8_MAX),
}


@dataclass(frozen=True)
class PrefillPolicy:
    # A nonzero threshold enables the per-request cap in upstream #285.
    threshold: int = 0
    decode_aware: bool = False


# GLM-5.4 traverses Core twice. Match the default upstream in-flight window.
P10_WINDOW = 2 * PW_BUDGET * 2
P10_ARMS = {
    "baseline": PrefillPolicy(),
    "adaptive1024": PrefillPolicy(threshold=1024),
    "adaptive512": PrefillPolicy(threshold=512),
    "occupancy": PrefillPolicy(decode_aware=True),
}


@dataclass(frozen=True)
class WindowArm:
    scheduled_tokens: int
    widths: tuple[int, ...]


# One capture per width. Never include the 2048 graph from the V9 experiment.
P11_WINDOW = P10_WINDOW
P11_BASE = PIECEWISE_MASKS["active"]
P11_ARMS = {
    "baseline": WindowArm(PW_BUDGET, P11_BASE),
    "fine": WindowArm(PW_BUDGET, (*P11_BASE[:-1], 896, V8_MAX)),
    "mid": WindowArm(1536, P11_BASE),
    "mid_graph": WindowArm(1536, (*P11_BASE, 1536)),
    "small": WindowArm(V8_MAX, P11_BASE),
}


# Isolate just one additional replay width within each scheduling budget.
P12_ARMS = {
    "baseline": P11_ARMS["baseline"],
    "wide": WindowArm(PW_BUDGET, PIECEWISE_SIZES),
    "mid": P11_ARMS["mid"],
    "mid_graph": P11_ARMS["mid_graph"],
}
P12_PAIRS = (("baseline", "wide"), ("mid", "mid_graph"))
WINDOW_ARMS = {"p11": P11_ARMS, "p12": P12_ARMS}


def window_plan(topic="p11"):
    return {
        arm: dict(budget=spec.scheduled_tokens, widths=list(spec.widths), window=P11_WINDOW)
        for arm, spec in WINDOW_ARMS[topic].items()
    }


def policy_plan():
    return {arm: asdict(spec) for arm, spec in P10_ARMS.items()}


def budget_plan():
    return {arm: asdict(spec) for arm, spec in BUDGET_ARMS.items()}


def pw_probe_arm(case):
    if case in (PW_TAIL, PW_LATE_TAIL):
        return "mixed_with_tails"
    if case in PW_JOINS:
        return "mixed"
    return None


def piecewise_key(width):
    return f"prefill/{width}xPW"


def piecewise_inventory(topic):
    return {
        f"{op}/{depth}/{width}"
        for width in capture_sizes(topic)
        for op, depth in (("prelude", 0), ("core", 0), ("core", 1), ("coda", 0))
    }


SPLIT = plan.Case("Split", 128, 16, 2, 2)
REVERSE_SPLIT = plan.Case("ReverseSplit", 128, 16, 2, 2)
# Submit a full W2-sized chunk together, independently of natural arrivals.
SPLIT_MAX = plan.Case("Split2048", 2048, 16, 16, 16)
PIECEWISE_PROBES = {
    SPLIT: (43, 73),
    plan.Case("Resplit", 128, 16, 3, 3): (40, 43, 45),
    REVERSE_SPLIT: (73, 43),
    # Growing the longest row to 256 would cross its last KV page.
    plan.Case("Split256", 256, 16, 2, 2): (83, 101),
    # A query longer than two pages exceeds the FULL multi-row query limit.
    plan.Case("Split512", 512, 16, 2, 2): (137, 271),
    plan.Case("Split1024", 1024, 16, 2, 2): (315, 517),
    SPLIT_MAX: (128,) * SPLIT_MAX.requests,
}
# One width control and three decompositions of the same 2048-token budget.
# All four exceed the row count or capacity of the common FULL layouts.
PROFILE_PROBES = {
    plan.Case(f"Profile{n}x{q}", n * q, 16, n, n): (q,) * n
    for n, q in ((16, 64), (16, 128), (8, 256), (1, 2048))
}
SPLIT_PROBES = {**PIECEWISE_PROBES, **PROFILE_PROBES}
CASES.update({c.key: c for c in (*capacity.CASES, *pure_plan.CASES, *SPLIT_PROBES)})
V2_GRAPH_TOPICS = ("batch", "mixed")
V2_GRAPH_UTILIZATION = 0.93
V3 = ("prompt", "overlap")
V5 = ("capacity", "stock")
CAPACITY_TOPICS = (*V5, "pure", *PIECEWISE_TOPICS)
DETAILED = ("routes", *CAPACITY_TOPICS)
ROUTE_TOPICS = (*V3, *DETAILED)
MEMORY_TOPICS = (*ROUTE_TOPICS, "reuse", *MOE_TOPICS)
WAVE_COUNTER_TOPICS = (*V3, *CAPACITY_TOPICS, "reuse")
GRAPH_TOPICS = (*V2_GRAPH_TOPICS, *ROUTE_TOPICS)
MIXED_BASE = (128, 1, 0)
TARGETS = {
    **{c.key: (c.width, 1, 0) for c in SINGLE},
    W1: (128, 1, 0),
    **{c.key: (128 * c.requests, c.requests, 0) for c in PACKED_PROBES},
    RAGGED.key: (512, 4, 0),
    W2: (2048, 16, 0),
    **{c.key: (128 + c.requests - 1, c.requests, c.requests - 1) for c in FOLLOWERS},
    PADDED.key: (132, 5, 4),
    WIDER.key: (260, 5, 4),
    PAIR.key: (260, 6, 4),
}


def followers(case):
    if case == PAIR:
        return 2
    return int(case in ARRIVALS or case in capacity.FOLLOWERS or case in PW_JOINS)


PROBE_TARGETS = {**TARGETS, **capacity.TARGETS, **pure_plan.TARGETS}


def target_layout(key):
    return PROBE_TARGETS[key]


def layouts(topic, arm):
    """Bound the captured inventory. Only one candidate adds a 16-way graph."""
    if topic in (*PIECEWISE_TOPICS, *MOE_TOPICS):
        return pure_plan.CAPTURES
    if topic == "pure":
        return pure_plan.layouts(arm)
    if topic in V5:
        return capacity.layouts(arm, phase3_layouts())
    if topic == "prompt":
        if arm == "control":
            return ()
        rows = [(n, 1, 0) for n in (64, 128, 256, 512, 1024)]
        rows.extend(((256, 2, 0, 128), (512, 4, 0, 256), (1024, 8, 0, 128)))
        if arm == "wide":
            rows.append((2048, 16, 0, 128))
    elif topic == "overlap":
        # Keep starter and standalone prompt graphs identical on both sides.
        rows = [(128, 1, 0), (256, 1, 0), (256, 2, 0, 128), (512, 4, 0, 128), (1024, 8, 0, 128)]
        if arm == "active":
            rows.extend(TARGETS[c.key] for c in FOLLOWERS)
            rows.extend((TARGETS[WIDER.key], (*TARGETS[PAIR.key], 128)))
    else:
        raise ValueError(topic)
    return tuple(sorted(rows))


def layout_key(layout):
    tokens, requests, decodes = layout
    return f"prefill/{tokens}x{requests}d{decodes}"


def prefill_config(rows):
    buckets = [row[0] for row in rows if row[1] == 1]
    multi = [list(row) for row in rows if row[1] > 1]
    extra = {}
    if buckets:
        extra["rlt_ascend_prefill_buckets"] = buckets
    if multi:
        extra["rlt_ascend_prefill_layouts"] = multi
    return extra


def phase3_layouts():
    """Use V3 prompt.active and add only the mixed layouts from overlap.active.

    This keeps the tested ragged four-request limit and excludes the 16-way
    bucket that regressed W2. Do not capture both 512x4 variants.
    """
    mixed = [row for row in layouts("overlap", "active") if row[2] > 0]
    return sorted([*layouts("prompt", "active"), *mixed])


def phase3_options():
    opts = plan.options("rlt_tp8")
    opts["worker_extension_cls"] = "experiments.glm54_w.phase3_worker.Phase3Worker"
    opts["additional_config"] = prefill_config(phase3_layouts())
    return opts


BOUNDS = {
    "prompt": (
        25,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        384,
        385,
        511,
        512,
        513,
        896,
        897,
        1023,
        1024,
        1025,
        25,
    ),
    "short": (25, 64, 65, 127, 128, 129, 255, 256, 257, 25),
    "long": (2047, 2048, 2049, 4095, 4096, 4097, 4096),
    "batch": (257, 384, 385, 511, 512, 513, 896, 897, 1023, 1024, 1025, 511),
}


@dataclass(frozen=True)
class Experiment:
    group: str
    priority: str
    cases: tuple[str, ...]
    arms: tuple[str, ...] = ("control", "active")
    # Optional startup configuration covering every arm in one engine.
    resident_start: str | None = None


_FIXED = tuple(c.key for c in capacity.FIXED)
_JOIN = tuple(c.key for c in capacity.FOLLOWERS)
_FILL = tuple(c.key for c in capacity.FILL)
_SHARED = (W2, *_FIXED, "Packed-C4-N4", "Overlap-C5-N5")
CAPACITY_CASES = {
    "off": (W1, W2),
    "single": (W1, W2, *_FIXED, "Packed-C4-N4"),
    "packed": _SHARED,
    "common": (W2, *_FIXED, "Overlap-C5-N5", W6, W7, *_JOIN),
    "mixed": (W2, *_FIXED, W6, W7, *_JOIN, *_FILL),
    "padded": (W2, *_FIXED, *_FILL),
}


PURE_CASES = pure_plan.cases(W1, W2)
REUSE_ARMS = ("control", "inputs", "anchors", "linked")


def reuse_flags(arm):
    stage = REUSE_ARMS.index(arm)
    return {
        "rlt_ascend_reuse_inputs": stage >= 1,
        "rlt_ascend_reuse_anchors": stage >= 2,
        "rlt_ascend_link_stages": stage >= 3,
    }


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
    "batch": Experiment(
        "v2", "P0", (*(c.key for c in (*SINGLE, *PACKED, RAGGED)), W2), resident_start="active"
    ),
    "mixed": Experiment("v2", "P0", tuple(c.key for c in OVERLAP), resident_start="active"),
    "stream": Experiment(
        "v2",
        "P0",
        (REFILL, W4),
        ("control", "running", "limited", "combined"),
        resident_start="control",
    ),
    "prompt": Experiment(
        "v3",
        "P0",
        (W1, *(c.key for c in (*SINGLE, *PACKED_PROBES, RAGGED)), W2),
        ("control", "active", "wide"),
        resident_start="wide",
    ),
    "overlap": Experiment("v3", "P0", tuple(c.key for c in ARRIVALS), resident_start="active"),
    # One delayed 128-token prompt joins four streams before the natural W workloads.
    "routes": Experiment("v4", "P0", ("Overlap-C5-N5", W2, W5, W6, W7), ("active",)),
    "capacity": Experiment(
        "v5",
        "P0",
        tuple(dict.fromkeys(k for keys in CAPACITY_CASES.values() for k in keys)),
        capacity.ARMS,
        resident_start="padded",
    ),
    "p15": Experiment("p15", "P0", (W1, W2, "W3-C4-N8", REFILL, W5), tuple(P15_ARMS)),
    "p13": Experiment("p13", "P0", (W1, W2, W5, REFILL), ("control", "shared", "mega")),
    "p12": Experiment(
        "p12", "P0", (SPLIT_MAX.key, REFILL, W4), tuple(P12_ARMS), resident_start="baseline"
    ),
    "p11": Experiment(
        "p11", "P0", (*PW_TRAFFIC, REFILL, W4), tuple(P11_ARMS), resident_start="baseline"
    ),
    "adaptive": Experiment(
        "p10", "P0", (*PW_TRAFFIC, REFILL, W4), tuple(P10_ARMS), resident_start="baseline"
    ),
    "pw_budget": Experiment(
        "v9", "P0", (*PW_TRAFFIC, REFILL, W4), tuple(BUDGET_ARMS), resident_start="wide"
    ),
    "pw_mix": Experiment(
        "v8",
        "P0",
        (*(c.key for c in PW_PROBES), *PW_TRAFFIC),
        PW_SCOPES,
        resident_start=PW_SCOPES[-1],
    ),
    "pw_profile": Experiment(
        "v71",
        "P0",
        tuple(c.key for c in PROFILE_PROBES),
        ("control", "wide"),
        resident_start="wide",
    ),
    "piecewise": Experiment(
        "v7",
        "P0",
        (*(c.key for c in PIECEWISE_PROBES), W1, "Equal-C2-N2", *PIECEWISE_TRAFFIC),
        tuple(PIECEWISE_MASKS),
        resident_start="wide",
    ),
    "pure": Experiment(
        "v6",
        "P0",
        tuple(dict.fromkeys(k for keys in PURE_CASES.values() for k in keys)),
        pure_plan.ARMS,
        resident_start="padded",
    ),
    "stock": Experiment("v5ref", "P0", _SHARED, ("single", "stock"), resident_start="stock"),
    "reuse": Experiment("stage", "P1", (W1, W2, "W3-C4-N8"), REUSE_ARMS, resident_start="linked"),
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


def cases(topic, arm):
    if topic == "pw_mix":
        tails = (PW_TAIL.key, PW_LATE_TAIL.key)
        if arm == "prefill":
            return tuple(k for k in TOPICS[topic].cases if k not in tails)
        if arm == "mixed_with_tails":
            return (*tails, *PW_TRAFFIC)
    if topic == "piecewise":
        # B serves as the reference for C. Only repeat points exposed to the new width.
        if arm == "control":
            return tuple(k for k in TOPICS[topic].cases if k != SPLIT_MAX.key)
        if arm == "wide":
            return (SPLIT_MAX.key, *PIECEWISE_TRAFFIC)
    if topic == "pure":
        return PURE_CASES[arm]
    if topic == "capacity":
        return CAPACITY_CASES[arm]
    if topic == "prompt":
        if arm == "control":
            return tuple(k for k in TOPICS[topic].cases if k != PACKED_PROBES[-1].key)
        if arm == "wide":
            return (PACKED_PROBES[-1].key, W2)
    return TOPICS[topic].cases


def bounds(topic, arm):
    if topic == "pure" and arm in ("off", "single"):
        return BOUNDS["prompt"]
    return () if arm == "wide" else BOUNDS.get(topic, ())


def revision(topic, arm):
    if arm not in TOPICS[topic].arms:
        raise ValueError((topic, arm))
    if arm == "control":
        return {"prepared": BASE, "anchors": PREPARED_BASE}.get(topic, PINS[topic])
    return PINS[topic]


def sessions(topic, isolated=False):
    """Map each engine directory to the logical measurements it owns."""
    exp = TOPICS[topic]
    if topic in ("pure", "reuse", *PIECEWISE_TOPICS) and isolated:
        raise ValueError(f"The {topic} comparison requires one shared capture and resident masks")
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
        **({"settings": {k: asdict(v) for k, v in P15_ARMS.items()}} if topic == "p15" else {}),
        **(
            {"policies": policy_plan(), "piecewise": capture_sizes(topic)}
            if topic == "adaptive"
            else {}
        ),
        **(
            {"budgets": window_plan(topic), "piecewise": capture_sizes(topic)}
            if topic in WINDOW_TOPICS
            else {}
        ),
        **({"budgets": budget_plan()} if topic == "pw_budget" else {}),
    )


def row_padding(topic, arm):
    return topic in PIECEWISE_TOPICS or (topic in CAPACITY_TOPICS and arm == "padded")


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
    if topic == "reuse":
        opts["worker_extension_cls"] = "experiments.glm54_w.reuse_worker.ReuseWorker"
        extra = reuse_flags(arm)
    elif topic in ROUTE_TOPICS:
        opts["worker_extension_cls"] = "experiments.glm54_w.v3_memory.MemoryWorker"
        if topic == "pw_profile":
            opts["worker_extension_cls"] = "experiments.glm54_w.v71_worker.TraceWorker"
        if topic == "p12":
            opts["worker_extension_cls"] = "experiments.glm54_w.p12_worker.WindowTraceWorker"
            opts["scheduler_cls"] = "experiments.glm54_w.budget_scheduler.ProfileWindowScheduler"
        elif topic == "p11":
            opts["scheduler_cls"] = "experiments.glm54_w.budget_scheduler.WindowScheduler"
        elif topic == "adaptive":
            opts["scheduler_cls"] = "experiments.glm54_w.budget_scheduler.AdaptiveScheduler"
        elif topic == "pw_budget":
            opts["scheduler_cls"] = "experiments.glm54_w.budget_scheduler.BudgetScheduler"
        extra = prefill_config(phase3_layouts() if topic == "routes" else layouts(topic, arm))
        if topic in PIECEWISE_TOPICS:
            extra["rlt_ascend_piecewise_sizes"] = list(capture_sizes(topic))
        if row_padding(topic, arm):
            extra["rlt_ascend_prefill_row_padding"] = True
    elif topic in V2_GRAPH_TOPICS:
        opts["gpu_memory_utilization"] = V2_GRAPH_UTILIZATION
        if topic == "mixed":
            # A follower may enter Prelude alone and join existing streams
            # in Core. Keep the single-request graph identical on both arms.
            extra["rlt_ascend_prefill_buckets"] = [MIXED_BASE[0]]
        if active:
            rows = sorted({TARGETS[k] for k in TOPICS[topic].cases})
            extra["rlt_ascend_prefill_layouts"] = [list(row) for row in rows if row[1] > 1]
            if topic == "batch":
                extra["rlt_ascend_prefill_buckets"] = [row[0] for row in rows if row[1] == 1]
    elif topic == "stream":
        opts["scheduler_cls"] = "experiments.glm54_w.stream_scheduler.StreamScheduler"
        opts["distributed_executor_backend"] = "experiments.glm54_w.stream_scheduler.StreamExecutor"
    elif topic == "fcfs":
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
    elif topic in MOE_TOPICS:
        treatment = P15_ARMS[arm].treatment if topic == "p15" else arm
        # Native operators, streams and quantized weight views are bound at init.
        opts["worker_extension_cls"] = "experiments.glm54_w.moe_worker.MoEWorker"
        extra = prefill_config(layouts(topic, arm))
        extra.update(
            rlt_ascend_prefill_row_padding=True,
            rlt_ascend_piecewise_sizes=list(capture_sizes(topic)),
            multistream_overlap_shared_expert=treatment == "shared",
            enable_fused_mc2=2 if treatment == "mega" else 0,
        )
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
    if case in PW_PROBES:
        # Fit even the largest starting cohort in one 2048-token step.
        d = case.requests - 1
        return [*(p[:64] for p in prompts[128][:d]), prompts[4096][d][: case.width]]
    if case in SPLIT_PROBES:
        if case == REVERSE_SPLIT:
            return batch(SPLIT, prompts)[::-1]
        lengths = SPLIT_PROBES[case]
        source = next(prompts[n] for n in (128, 1024, 4096) if n >= max(lengths))
        return [p[:n] for p, n in zip(source, lengths)]
    if case in pure_plan.CASES:
        return pure_plan.batch(case, prompts)
    if case in capacity.CASES:
        return capacity.batch(case, prompts)
    if case in (PADDED, WIDER):
        return [*prompts[128][:4], prompts[1024][4][: case.width]]
    if case == RAGGED:
        # 488 live rows, padded inside the last query's second KV page.
        return [p[:n] for p, n in zip(prompts[1024], (101, 102, 103, 182))]
    if case in SINGLE:
        return [p[: case.width] for p in prompts[1024][: case.requests]]
    if case == MIX:
        widths = (128, 4096, 64, 2048)
        return [p[: widths[i % len(widths)]] for i, p in enumerate(prompts[4096][: case.requests])]
    return prompts[case.width][: case.requests]
