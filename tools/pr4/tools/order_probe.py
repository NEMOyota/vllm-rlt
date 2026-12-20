"""In-process CPU control for queue order vs. aging, pinned to standalone e309a49."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
from unittest.mock import patch

import vllm_rlt.core.ready_queue as queue
from vllm.v1.request import RequestStatus
from progress_cpu import check


def run(scene, n, blocks, aging, running_sort):
    mode = "G2" if aging else "G1"
    counts = Counter()

    def ordered(items, *, key):
        assert all(isinstance(i, queue.ReadyWork) for i in items)
        original = sorted(items, key=key)
        baseline = sorted(items, key=queue.ReadyWork.request_sort_key)
        active = sorted(
            items,
            key=lambda item: (
                item.state.request.status != RequestStatus.RUNNING,
                item.request_sort_key(),
            ),
        )
        counts["views"] += 1
        counts["views_with_different_order"] += int(active != baseline)
        assert original == (active if aging else baseline)
        return active if running_sort else baseline

    # This masks just the two calls to sorted() in the pinned queue module.
    # The actual scheduler and its unmodified aging logic still run.
    with patch.object(queue, "sorted", ordered, create=True):
        row = check(scene, n, blocks, mode)
    assert row["balanced"] and row["drained"] and counts["views"]
    return dict(**row, running_sort=running_sort, running_aging=aging, **counts)


def main(source, dest):
    digest = hashlib.sha256(Path(queue.__file__).read_bytes()).hexdigest()
    assert digest == "dcea2ff7213a24ca4b8d19fcbf0e1b5a8140d016dcd37001df186901ea684a5a"
    with source.open() as f:
        ref = {
            (r["scene"], int(r["extra_arrivals"]), int(r["kv_blocks"]), r["arm"]): r
            for r in csv.DictReader(f)
            if r["arm"] in ("G1", "G2")
        }
    assert len(ref) == 36
    results = []
    counts = Counter()
    for scene, n, b in sorted({k[:3] for k in ref}):
        for aging in [False, True]:
            for order in [False, True]:
                r = run(scene, n, b, aging, order)
                r["variant"] = {
                    (False, False): "G1 control",
                    (True, True): "G2 control",
                    (False, True): "ordering only",
                    (True, False): "aging only",
                }[aging, order]
                for arm in ("G1", "G2"):
                    expected = ref[scene, n, b, arm]
                    if order == aging and arm == r["arm"]:
                        for field, observed in expected.items():
                            if r[field] is not None:
                                assert str(r[field]) == observed, (
                                    field,
                                    r[field],
                                    observed,
                                )
                    same = r["trace_sha256"] == expected["trace_sha256"]
                    r["matches_" + arm] = same
                    counts[r["variant"] + " matches " + arm] += int(same)
                results.append(r)
        print(
            scene,
            n,
            b,
            "admissions",
            [r["probe_admission"] for r in results[-4:]],
            flush=True,
        )
    assert len(results) == 72
    with dest.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print("Trace comparisons across 18 scenarios", dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sustained", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    main(args.sustained, args.out)
