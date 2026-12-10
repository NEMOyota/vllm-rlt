"""Compare actual recomputation of preempted member 7, with request/position alignment."""

import sys, json
from pathlib import Path
import torch

root = Path(sys.argv[1])
case = root / "export/tp4-sync-100"
arms = {}
for a in "BC":
    seen = sorted(
        root.glob(f"runs/natural-tp4-{a}-sync-100-*/*/data/recompute-s*-r0.pt")
    )
    if not seen:
        continue
    arms[a] = seen[0].parent
if len(arms) != 2:
    raise SystemExit("missing recomputation witness")


def norm(x):
    return [(s[0].split("qualC8s")[-1].split("-")[0], *s[1:]) for s in x]


def diff(a, b):
    if a is None or b is None:
        return None
    assert a.shape == b.shape and a.dtype == b.dtype
    x = a.contiguous().reshape(-1)
    y = b.contiguous().reshape(-1)
    neq = (
        (
            x.view(torch.uint8).reshape(x.numel(), -1)
            != y.view(torch.uint8).reshape(y.numel(), -1)
        ).any(1)
        if x.numel()
        else torch.zeros(0, dtype=torch.bool)
    )
    return dict(
        shape=list(a.shape),
        neq=int(neq.sum()),
        elements=x.numel(),
        max_abs=(x.double() - y.double()).abs().max().item() if x.numel() else None,
    )


records = []
for p in sorted(arms["B"].glob("recompute-s*-r*.pt")):
    q = arms["C"] / p.name
    if not q.exists():
        raise ValueError("unmatched recompute stage " + p.name)
    x, y = [torch.load(f, map_location="cpu", weights_only=False) for f in (p, q)]
    assert norm(x["rows"]) == norm(y["rows"]) and x["span"] == y["span"]
    i, j = x["span"]
    stats = {}
    for key in ("input_stack", "output_stack", "output"):
        a, b = x[key], y[key]
        victim = lambda v: None if v is None else v[:, i:j] if v.ndim >= 3 else v[i:j]
        stats[key] = {"all": diff(a, b), "victim": diff(victim(a), victim(b))}
    records.append(
        dict(
            file=p.name,
            rows=norm(x["rows"]),
            widths=[x["width"], y["width"]],
            modes=[x["mode"], y["mode"]],
            fallback=[x["fallback"], y["fallback"]],
            stats=stats,
        )
    )
(case / "victim-recomputation-stages.json").write_text(json.dumps(records, indent=2))
