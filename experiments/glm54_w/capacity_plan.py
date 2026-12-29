"""V5. Keep the V4 graph count, vary one dispatch rule per comparison."""

from __future__ import annotations

from .plan import Case


class FixedShare(Case):
    """Use the original ShareGPT prompts and fixed-length generations."""

    @property
    def ignore_eos(self) -> bool:
        return True


# The order of the arms is also the order of the adjacent comparisons.
ARMS = ("off", "single", "packed", "common", "mixed", "padded")
FIXED = tuple(FixedShare("Share64", None, 64, c, 64) for c in (8, 32))
PACKED = tuple(Case("Fill", 128, 16, n, n) for n in (3, 5, 7))
RAGGED = Case("FillRagged", 512, 16, 3, 3)
FILL = (*PACKED, RAGGED)

# (live decode streams, delayed prompt tokens, prompt capacity).
# Derived from the V4 single-prompt groups. No dummy decode streams.
JOINS = ((7, 14, 24), (7, 158, 160), (31, 47, 48))
FOLLOWERS = tuple(Case(f"Join{n}", n, 32, d + 1, d + 1) for d, n, _ in JOINS)
HOT = tuple((d + cap, d + 1, d) for d, _, cap in JOINS)
TARGETS = {
    **{c.key: target for c, target in zip(FOLLOWERS, HOT)},
    **{c.key: (512, 4, 0) if c.requests == 3 else (1024, 8, 0) for c in FILL},
}
CASES = (*FIXED, *FILL, *FOLLOWERS)
# Replace three unused V4 layouts rather than growing the resident pool.
# The exact Phase 3 comparison is separately available with the stock inventory.
COLD = {(260, 5, 4), (260, 6, 4), (136, 9, 8)}


def layouts(arm, stock):
    if arm == "off":
        return ()
    if arm == "single":
        return tuple(r for r in stock if r[1] == 1)
    if arm == "packed":
        return tuple(r for r in stock if not r[2])
    if arm == "stock":
        return tuple(stock)
    common = [r for r in stock if r[:3] not in COLD]
    if arm == "common":
        return tuple(common)
    if arm in ("mixed", "padded"):
        return tuple(sorted([*common, *HOT]))
    raise ValueError(arm)


def batch(case, prompts):
    if case == RAGGED:
        return [p[:n] for p, n in zip(prompts[1024], (110, 123, 155))]
    if case in FOLLOWERS:
        # Even 31 starters fit together in the ordinary 2048-token budget.
        d = case.requests - 1
        return [*(p[:64] for p in prompts[128][:d]), prompts[1024][d][: case.width]]
    return prompts[case.width][: case.requests]
