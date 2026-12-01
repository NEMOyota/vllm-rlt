"""Frozen PR1 numerical workload generator from 4b8bb5f (30 cases, unchanged RNG)."""

import random
from dataclasses import dataclass

BLOCK = 16
SEED = 168
OUTPUTS = 16
ARMS = ("off", "miss", "reuse")


@dataclass(frozen=True)
class Case:
    prefix: int
    suffix: int
    count: int = 1
    hot: int = 1
    tight_pool: bool = False
    churn: int = 0

    def starts(self, arm):
        reusable = min(self.prefix, self.prefix + self.suffix - 1) // BLOCK * BLOCK
        return {
            f"target-{i}": reusable if arm == "reuse" and i < self.hot and not self.churn else 0
            for i in range(self.count)
        }


FULL = {
    **{f"p{p}_s8": Case(p, 8) for p in (128, 256, 384, 512, 1024)},
    **{f"edge_p{p}": Case(p, 8) for p in (0, 15, 16, 17, 127, 129)},
    "repeat_p128": Case(128, 0),
    **{f"total512_p{p}": Case(p, 512 - p) for p in (0, 128, 256, 384, 512)},
    **{f"p128_s{s}": Case(128, s) for s in (1, 32, 128)},
    **{
        f"c{n}_h{h}": Case(128, 16, n, h)
        for n, h in ((1, 1), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2), (4, 4))
    },
    "resident_p64": Case(64, 8, tight_pool=True),
    "evicted_p64": Case(64, 8, tight_pool=True, churn=2),
    "c4_h3": Case(128, 16, 4, 3),
}


def workload(case, vocab, *, seed=SEED):
    """Generate paired donors and targets; preserve the historical seed by default."""
    rng = random.Random(seed)
    target = rng.choices(range(vocab), k=case.prefix + case.suffix)
    donor = target.copy()
    if case.suffix:
        donor[case.prefix] = (target[case.prefix] + 1) % vocab
    miss = donor.copy()
    miss[0] = (donor[0] + 1) % vocab
    reserved = {target[0], donor[0], miss[0]}
    if case.suffix:
        reserved.update((target[case.prefix], donor[case.prefix]))
    candidates = rng.sample(range(vocab), case.count + len(reserved))
    markers = [t for t in candidates if t not in reserved][: case.count]
    targets = {}
    for i in range(case.count):
        tokens = target.copy()
        if i and case.suffix:
            tokens[case.prefix :] = rng.choices(range(vocab), k=case.suffix)
            tokens[case.prefix] = markers[i]
        if i >= case.hot:
            tokens[0] = markers[i]
        targets[f"target-{i}"] = tokens
    fillers = []
    if case.churn:
        reserved.update(markers)
        count = case.count * case.churn
        candidates = rng.sample(range(vocab), count + len(reserved))
        for marker in [t for t in candidates if t not in reserved][:count]:
            tokens = rng.choices(range(vocab), k=len(donor) + OUTPUTS - 1)
            tokens[0] = marker
            fillers.append(tokens)
    return donor, miss, targets, fillers
