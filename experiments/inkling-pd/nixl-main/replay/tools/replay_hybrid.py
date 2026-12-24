"""Replay allocator decisions offline. No model tensors or simulated NIXL transfers."""

from pathlib import Path
import sys
import json
import csv
import torch
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
    FullAttentionManager,
)
from vllm.v1.request import Request, RequestStatus
from vllm.sampling_params import SamplingParams
from vllm_rlt.core.kv_reservation import LoopKVCacheManager
from collections import defaultdict

root, target = map(Path, sys.argv[1:])
cfg = json.loads((root / "effective.json").read_text())["D"]
groups = []
for j, ((size, nbytes, nlayers), reach) in enumerate(
    zip(cfg["groups"], cfg["reach"], strict=True)
):
    spec = kvi.AttentionSpec(
        block_size=size,
        num_kv_heads=nbytes // (nlayers * size * 4 * 64),
        head_size=64,
        dtype=torch.bfloat16,
    )
    assert spec.page_size_bytes * nlayers == nbytes
    layer = (
        SlidingWindowManager.layer_config(spec, sliding_window=reach + 1)
        if reach
        else FullAttentionManager.layer_config(spec)
    )
    groups.append(
        kvi.KVCacheGroup.from_layers(
            {f"cache{j}.layer{i}": layer for i in range(nlayers)}
        )
    )


def manager():
    return LoopKVCacheManager(
        kvi.KVCacheConfig(cfg["blocks"], [], groups),
        4608,
        64,
        16,
        enable_caching=cfg["prefix"],
        collect_stats=False,
    )


def stream(file):
    return [json.loads(x) for x in (root / file).read_text().splitlines()]


data = defaultdict(dict)
for row in stream("D-events.jsonl"):
    if row["case"] == "start":
        data[row["rid"]][row["action"]] = row
clients = sorted(
    [x for w in stream("warmup.jsonl") for x in w["requests"]],
    key=lambda r: r["submit_stream"],
)
sched = []
for i, ((rid, d), cl) in enumerate(zip(data.items(), clients, strict=True)):
    d["L"] = d["first"]["position"]
    assert (
        cl["status"] == "PASS"
        and len(cl["ids"]) == len(cl["events"])
        and all(x[1] == 1 for x in cl["events"])
    )
    for act in ["dest", "first", "release_attempt"]:
        sched.append((d[act]["t"], i, act, 0, rid))
    for step in range(1, len(cl["ids"]) - 1):
        sched.append((int(1e9 * cl["events"][step][0]), i, "advance", step, rid))


def tables(manager, rid):
    return [
        [x.block_id for x in e if x.block_id] for e in manager.get_blocks(rid).blocks
    ]


def flat(groups):
    return {b for g in groups for b in g}


def simulate(enforce_reuse_check):
    m = manager()
    jobs = {}
    actions = []
    snapshots = []
    allocated = {}
    collected = {}
    for t, i, act, step, rid in sorted(sched):
        d = data[rid]
        L = d["L"]
        if act == "dest":
            req = Request(rid, [1] * (L + 1), SamplingParams(max_tokens=32), None)
            jobs[rid] = req
            assert (
                m.allocate_slots(
                    req,
                    1,
                    num_external_computed_tokens=L,
                    delay_cache_blocks=True,
                    skip_zeroing_group_ids=set(range(len(groups))),
                )
                is not None
            )
        req = jobs[rid]
        if act in ("advance", "first"):
            req.num_computed_tokens = L + step
            req.status = RequestStatus.RUNNING
            if not enforce_reuse_check or not m.can_reuse_slots(req, 1):
                assert m.allocate_slots(req, 1, delay_cache_blocks=True) is not None
            req.append_output_token_ids(1)
        e = tables(m, rid)
        if act in ("dest", "first", "release_attempt"):
            real = set(d[act]["physical"])
            diff = flat(e) ^ real
            assert not diff, (i, act, diff)
            if act == "dest":
                assert len(e) == 12
                # At these block-aligned prompt lengths the final block of
                # each group is reserved for the first uncomputed token.
                assert all(L % g[0] == 0 for g in cfg["groups"])
                assert flat([a[:-1] for a in e]) == set(d[act]["pages"])
            snapshots.append(
                dict(
                    id=rid,
                    event=act,
                    prompt=L,
                    physical=len(real),
                    symmetric_difference=len(diff),
                    target_match=True if act == "dest" else None,
                )
            )
        if act == "release_attempt":
            m.free(req)
            del jobs[rid]
            e = [[] for _ in groups]
        prev = collected.get(rid, [[] for _ in groups])
        for j, (a, b) in enumerate(zip(prev, e, strict=True)):
            for block in sorted(set(a) - set(b)):
                assert allocated.pop(block) == (rid, j)
                actions.append(
                    dict(
                        block=block,
                        event="free",
                        id=rid,
                        group=j,
                        action=act,
                        offset=step if act == "advance" else None,
                        order=len(actions),
                    )
                )
            for block in sorted(set(b) - set(a)):
                assert block not in allocated
                allocated[block] = (rid, j)
                actions.append(
                    dict(
                        block=block,
                        event="allocate",
                        id=rid,
                        group=j,
                        action=act,
                        offset=step if act == "advance" else None,
                        order=len(actions),
                    )
                )
        collected[rid] = e
        assert len(allocated) + m.block_pool.get_num_free_blocks() + 1 == cfg["blocks"]
    assert not allocated and not jobs
    return snapshots, actions


snapshots, actions = simulate(True)
assert (snapshots, actions) == simulate(False)
flags = [
    row
    for row in csv.DictReader((target / "reuse.csv").read_text().splitlines())
    if float(row["gap_ms"]) < 0
]
details = []
for r in flags:
    assert r["role"] == "D" and r["case"] == r["old_case"] == "start"
    block = int(r["block"])
    old, new = r["old_id"], r["id"]
    indexed = [e for e in actions if e["block"] == block]

    def unique(rid, event, why):
        seq = [
            i
            for i, e in enumerate(indexed)
            if e["id"] == rid and e["event"] == event and e["action"] == why
        ]
        assert len(seq) == 1, (rid, event, why, seq)
        return seq[0]

    a = unique(old, "allocate", "dest")
    b = unique(new, "allocate", "dest")
    assert (
        b == a + 2
        and indexed[a + 1]["event"] == "free"
        and indexed[a + 1]["action"] == "advance"
    )
    assert indexed[a + 1]["offset"] == 3 and indexed[a + 1]["group"] < 6
    receipt = data[old]["receipt"]["t"]
    next_post = data[new]["dest"]["t"]
    assert next_post > receipt
    details.append(
        dict(
            block=block,
            old_id=old,
            id=new,
            old_group=indexed[a]["group"],
            next_group=indexed[b]["group"],
            old_receipt_to_next_dest_ms=(next_post - receipt) / 1e6,
            old_request_end_gap_ms=float(r["gap_ms"]),
            old_drop_at_decode_offset=indexed[a + 1]["offset"],
            next_drop_at_decode_offset=indexed[b + 1]["offset"],
            reacquired_by_old_at_offset=next(
                (
                    x["offset"]
                    for x in indexed[b + 1 :]
                    if x["id"] == old and x["event"] == "allocate"
                ),
                None,
            ),
        )
    )
assert len(details) == 12 and len(snapshots) == 33


def table(file, rows):
    with (target / file).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


table("allocator-overlaps.csv", details)
table("allocator-anchors.csv", snapshots)
table("allocator-steps.csv", actions)
summary = {
    "scope": "CPU block allocator replay of 11 archived warmup requests, not a GPU trace",
    "d_requests": len(clients),
    "matched_physical_snapshots": len(snapshots),
    "matched_read_targets": len(clients),
    "warnings": len(flags),
    "sliding_releases_before_reuse": len(details),
    "concurrent_owners_in_cpu_replay": 0,
    "same_with_reuse_check_disabled": True,
    "inflight_aliases_observed": sum(
        x["old_receipt_to_next_dest_ms"] <= 0 for x in details
    ),
    "minimum_receipt_margin_ms": min(x["old_receipt_to_next_dest_ms"] for x in details),
    "events": len(actions),
}
print(json.dumps(summary))
(target / "allocator-replay.json").write_text(json.dumps(summary, indent=2) + "\n")
