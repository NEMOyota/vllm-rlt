"""Single-engine ablation of fresh-prompt ACLGraph dispatch.

Only the replay mask changes. Geometry is independent of the timed workloads.
"""

from __future__ import annotations

from . import plan
from .capacity_plan import FixedShare

ARMS = ("off", "single", "packed", "padded")
SINGLE = tuple((n, 1, 0) for n in (64, 128, 256, 512, 1024))
# Budget a page per physical row on average. Leave room for uneven lengths
# up to twice the mean while reserving at least two tokens per other query.
PAGE = plan.options("rlt_tp8")["block_size"]
MULTI = tuple((n * PAGE, n, 0, min(2 * PAGE, n * PAGE - 2 * (n - 1))) for n in (2, 4, 8))
CAPTURES = tuple(sorted(SINGLE + MULTI))


def layouts(arm):
    if arm == "off":
        return ()
    if arm == "single":
        return SINGLE
    if arm in ("packed", "padded"):
        return CAPTURES
    raise ValueError(arm)


# Avoid the first 64 rows used for route discovery. Refill naturally, even
# when it produces a mixed group. Never time an artificial decode prefix.
SHARE_START = 64
SHARE = tuple(FixedShare("ShareNext", None, 64, c, 64) for c in (8, 32))
# Equal totals can have unequal per-query lengths. Both belong to C.
EXACT = {
    **{plan.Case("Equal", 128, 16, n, n): (128,) * n for n in (2, 4, 8)},
    plan.Case("Uneven", 512, 16, 4, 4): (96, 160, 108, 148),
}
# D adds both a causal suffix on the last query and independent dummy rows.
# The same three prompts are also replayed in reverse admission order.
THREE = plan.Case("Rows", 512, 16, 3, 3)
REVERSE = plan.Case("Reverse", 512, 16, 3, 3)
PADDED = {
    plan.Case("Tail", 512, 16, 4, 4): (101, 102, 103, 182),
    THREE: (105, 118, 164),
    REVERSE: (164, 118, 105),
    plan.Case("Rows", 1024, 16, 5, 5): (140, 96, 145, 130, 150),
    plan.Case("Rows", 1024, 16, 6, 6): (142, 140, 133, 132, 129, 123),
    plan.Case("Rows", 1024, 16, 7, 7): (140, 119, 134, 137, 131, 129, 128),
}
PROBES = {**EXACT, **PADDED}
TARGETS = {c.key: next(row[:3] for row in MULTI if row[1] >= c.requests) for c in PROBES}
CASES = (*SHARE, *PROBES)


def cases(w1, w2):
    natural = (w2, *(c.key for c in SHARE))
    exact = tuple(c.key for c in EXACT)
    padded = tuple(c.key for c in PADDED)
    return {
        "off": (w1, *natural),
        "single": (w1, *natural, *exact),
        "packed": (*natural, *exact, *padded),
        "padded": (*natural, *padded),
    }


def batch(case, prompts):
    if case in SHARE:
        return prompts[None][SHARE_START : SHARE_START + case.requests]
    if case == REVERSE:
        return batch(THREE, prompts)[::-1]
    return [p[:n] for p, n in zip(prompts[1024], PROBES[case])]
