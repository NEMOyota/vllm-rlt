"""Compare the real victim's complete valid history until the first archived post-recovery sample."""

from pathlib import Path
import sys, json
import torch

r = Path(sys.argv[1])
arms = {}
for arm in "BC":
    paths = list(r.glob(f"runs/natural-tp4-{arm}-sync-100-*/*/data/victim-pos8-0.pt"))
    if not paths:
        raise SystemExit(f"missing completed follow-up for {arm}")
    arms[arm] = paths[0].parent


def norm(rows):
    return [[row[0].split("qualC8s")[-1].split("-")[0], *row[1:]] for row in rows]


def get(d, rank):
    return [
        json.loads(line)
        for line in (d / f"victim-decode-{rank}.jsonl").read_text().splitlines()
    ]


history = {}
windows = {}
for rank in range(4):
    aa, bb = [get(d, rank) for d in arms.values()]
    assert len(aa) == len(bb)
    windows[rank] = []
    for a, b in zip(aa, bb):
        assert (a["stage"], a["op"], norm(a["rows"])) == (
            b["stage"],
            b["op"],
            norm(b["rows"]),
        )
        windows[rank].append(
            dict(
                stage=a["stage"],
                op=a["op"],
                rows=norm(a["rows"]),
                widths=[a["width"], b["width"]],
                required=[a["required"], b["required"]],
            )
        )
    for pos in range(5, 9):
        a, b = [
            torch.load(
                d / f"victim-pos{pos}-{rank}.pt", map_location="cpu", weights_only=False
            )
            for d in arms.values()
        ]
        assert norm(a["rows"]) == norm(b["rows"]) and a["pos"] == b["pos"] == pos
        mismatch = {}
        for name, x in a["values"].items():
            y = b["values"][name]
            assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
            mask = x.contiguous().view(torch.int16) != y.contiguous().view(torch.int16)
            if mask.any():
                mismatch[name] = dict(
                    neq=int(mask.sum()),
                    n=x.numel(),
                    max_abs=(x.double() - y.double()).abs().max().item(),
                )
        history[f"{pos}/{rank}"] = dict(owners=len(a["values"]), unequal=mismatch)
(r / "export/tp4-sync-100/victim-pos5-to8.json").write_text(
    json.dumps(
        dict(
            runs={k: v.parent.name for k, v in arms.items()},
            trajectory=windows,
            history=history,
        ),
        indent=2,
    )
    + "\n"
)
