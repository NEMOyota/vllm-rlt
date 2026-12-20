"""Finite overload prefixes on a real scheduler. No time or GPU model is simulated."""

from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path
import sys

from tests.plugin.conftest import scheduler_config_factory
from tests.plugin._scheduler_helpers import request, complete
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from dispatch_probe import DispatchProbe

mk = scheduler_config_factory.__wrapped__()
MODES = {"legacy": "legacy", "G1": "lookahead", "G2": None, "G3": "shared_prefill"}


def arrivals(scene, count):
    # Each case inserts a designated head probe before all replenishing work.
    if scene == "short-probe":
        initial = [(0, 53, 10)]
        test = (4, 4, 8)
        more = (8, 45, 7)
    elif scene == "long-probe":
        initial = [(0, 5, 15)] * 7
        test = (4, 53, 10)
        more = (3, 5, 10)
    else:
        initial = [(0, 51, 5)] * 11
        test = (1, 3, 8)
        more = (7, 45, 7)
    stride, n, k = more
    fixed = [*initial, test] + [(test[0] + 1 + j * stride, n, k) for j in range(count)]
    return fixed, len(initial)


def check(scene, n, blocks, arm):
    stream, watch = arrivals(scene, n)
    target = f"p{watch:03d}"
    policy = MODES[arm]
    c, kv = mk(
        async_scheduling=True,
        max_num_seqs=8,
        max_model_len=80,
        max_num_batched_tokens=16,
        num_kv_blocks=blocks,
        additional_config={"rlt_inkling_scheduling": policy} if policy else {},
    )
    c.max_concurrent_batches = 2
    c.max_in_flight_tokens = 32
    stats = Counter()
    first = {}
    admit = {}
    done = {}
    digest = hashlib.sha256()
    events = []

    class Probe(DispatchProbe, LoopAsyncScheduler):
        def trace_event(self, event, **e):
            if event != "dispatch":
                return
            assert not e["bad_core"]
            digest.update(
                json.dumps(
                    [tick, e["op"], e["chosen"], e["admitted"]], separators=(",", ":")
                ).encode()
            )
            if e["rows"]:
                stats["dispatches"] += 1
                if (
                    target not in admit
                    and target in e["waiting"]
                    and target not in e["admitted"]
                ):
                    reason = e["waiting"][target][1]
                    stats[reason] += 1
                    if reason == "eligible_snapshot" and e["op"] == "prelude":
                        stats["eligible_preludes"] += 1
            if (
                target not in admit
                and target in e["waiting"]
                and target not in e["admitted"]
            ):
                stats["overtakers"] += sum(
                    int(rid[1:]) > watch for rid in e["admitted"] if rid not in admit
                )
            for rid in e["admitted"]:
                admit.setdefault(rid, tick)
            if target in e["chosen"]:
                events.append((tick, e["op"], e["rows"], e["free"], e["slots"]))

        def _preempt_request(self, state):
            stats["preemptions"] += 1
            if state.request.request_id == target:
                stats["probe_preemptions"] += 1
            return super()._preempt_request(state)

    s = Probe(c, kv, None, 4, None)
    pool = s._kv_cache_manager.block_pool
    cap = pool.get_num_free_blocks()
    queue = deque()
    todo = deque(enumerate(stream))
    allq = {}
    watching = {}
    for tick in range(16000):
        while todo and todo[0][1][0] == tick:
            i, (at, prompt, length) = todo.popleft()
            rid = f"p{i:03d}"
            r = request(rid, prompt=[111] * prompt, max_tokens=length, loops=3)
            r.arrival_time = 100 + at + i * 0.001
            s.add_request(r)
            allq[rid] = r
            watching[rid] = r
        if not s._request_states and not queue:
            if not todo:
                break
            continue
        step = s.schedule()
        if step.spans:
            queue.append(step)
        if queue and (not step.spans or len(queue) >= 2):
            complete(s, queue.popleft())
        for rid, r in list(watching.items()):
            if r.num_output_tokens:
                first.setdefault(rid, tick)
            if r.is_finished() and rid not in s._request_states:
                done[rid] = tick
                del watching[rid]
    drained = not s._request_states and not queue and not todo and not watching
    balanced = pool.get_num_free_blocks() == cap and all(
        not r.num_output_placeholders for r in allq.values()
    )
    if drained:
        assert balanced and set(first) == set(done) == set(admit) == set(allq)
        assert all(
            list(r.output_token_ids) == [42] * r.max_tokens for r in allq.values()
        )
    begin = stream[watch][0]
    last = stream[-1][0]

    def at(d):
        return d[target] - begin if target in d else None

    rec = dict(
        scene=scene,
        extra_arrivals=n,
        kv_blocks=blocks,
        arm=arm,
        requests=len(stream),
        completed=len(done),
        drained=drained,
        balanced=balanced,
        ticks=tick,
        last_arrival=last,
        probe_admission=at(admit),
        probe_first=at(first),
        probe_last=at(done),
        probe_admitted_while_arriving=admit.get(target, 16001) < last,
        first_while_arriving=first.get(target, 16001) < last,
        worst_admission=max(
            [admit[r] - stream[int(r[1:])][0] for r in admit], default=None
        ),
        largest_probe_dispatch_gap=max(
            [b[0] - a[0] for a, b in zip(events, events[1:])], default=None
        ),
        **{
            k: stats[k]
            for k in (
                "dispatches",
                "overtakers",
                "slots",
                "kv_at_entry",
                "prefill_window",
                "not_ready",
                "eligible_snapshot",
                "eligible_preludes",
                "preemptions",
                "probe_preemptions",
            )
        },
        trace_sha256=digest.hexdigest(),
    )
    return rec


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for scene in ("short-probe", "long-probe", "backlog-probe"):
        for blocks in (256, 48):
            for n in (24, 72, 144):
                for arm in MODES:
                    a = check(scene, n, blocks, arm)
                    rows.append(a)
                    print(
                        scene,
                        blocks,
                        n,
                        arm,
                        a["probe_admission"],
                        a["probe_first"],
                        a["overtakers"],
                        a["drained"],
                        flush=True,
                    )
                    with (out / "sustained.csv").open("w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(a), lineterminator="\n")
                        w.writeheader()
                        w.writerows(rows)
    assert all(r["drained"] and r["balanced"] for r in rows)
