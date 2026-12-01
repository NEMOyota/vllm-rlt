"""Frozen runtimes, acceptance inventory, and same-card execution order."""

from benchmarks.ascend_phase2.fixtures import FULL

BASE = "4821d47cec92aa1d7d2ec4be5f589d19b2794ae3"
FINAL = "7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b"
SEEDS = (
    114281796,
    273728779,
    355234819,
    421559278,
    641794792,
    770929007,
    797543261,
    1179450028,
    1560366951,
    1727668039,
)
UPSTREAM = {
    "main": BASE,
    "168": {"merged": True, "head": "c611c100d88295e2ba7bfa7fa4646040d97ee073"},
    "190": {"merged": False, "head": "fa6e7a481a2d71fc1244d3d987a4b1dac826bd07"},
    "217": {"merged": False, "head": "24624ad352398ffb4d7bfc5e5a4b8be7e80c5101"},
    "checked": "2026-12-01",
}
CATEGORIES = {
    "function": [
        "tests/test_ascend_prefix_cache_contract.py",
        "tests/test_generated_kv.py",
        "tests/test_generated_leaf_eviction.py",
        "tests/test_incremental_prefix_hash.py",
    ],
    "numeric": ["tests/test_ascend_checkpoint.py", "tests/test_ascend_varlen_prefill.py"],
    "performance": [
        "benchmarks/ascend_phase2/workload.py",
        "tests/test_ascend_resident_capacity.py",
    ],
    "boundaries": [
        "tests/test_kv_cache.py",
        "tests/test_prefix_growth.py",
        "tests/test_ascend_kv.py",
    ],
    "compatibility": [
        "tests/test_ascend_serving.py",
        "tests/test_ascend_compatibility.py",
        "tests/test_ascend_packed_prefill.py",
    ],
    "regression": [
        "tests/test_stage_engine.py",
        "tests/test_scheduler_selection.py",
        "tests/test_engine.py",
        "tests/test_dory.py",
        "tests/test_npu_async.py",
    ],
    "stability": [
        "benchmarks/ascend_phase2/scenarios.py",
        "tests/test_ascend_phase2.py",
        "tests/test_generated_leaf_eviction.py",
    ],
}
SECTIONS = ("performance", "numeric", "special", "stability", "regression")


def jobs(sections=SECTIONS):
    rows = []

    def add(kind, name, slot, arm="B", **kw):
        rows.append(dict(kind=kind, name=name, slot=slot, arm=arm, **kw))

    if "performance" in sections:
        for i, w in enumerate(("W1", "W2", "W3", "W4", "W5")):
            orders = ["ABCD", "DCBA"] if w != "W4" else ["ABCD", "DCBA", "BADC", "CDAB"]
            for j, order in enumerate(orders, 1):
                for a in order:
                    add("time", f"{w}-r{j}-{a}", i, a, case=w, round=j)
        for i, w in enumerate(("W1", "W2", "W3", "W4", "W5")):
            for a in "ABCD":
                add("audit", f"{w}-audit-{a}", i, a, case=w)
    if "numeric" in sections:
        for i, seed in enumerate(SEEDS):
            for a in "ABCD":
                add("matrix", f"seed-{seed}-{a}", i % 8, a, seed=seed, cases=list(FULL))
            add("dialogue", f"turn-{seed}", i % 8, seed=seed)
    if "special" in sections:
        add("dialogue", "turn-long", 6, seed=797543261, long=True)
        for k in ("boundary", "fia", "hf"):
            add(k, k, 5)
    if "stability" in sections:
        for i, name in enumerate(("S1", "S2", "S3")):
            add("stability", name, 5 + i, case=name, cycles=3)
    if "regression" in sections:
        for a in "AB":
            add("npu-tests", "npu-tests-" + a, 7, a)
    return rows
