"""Check actual differing positions and values in all three controls at the first operator."""

from pathlib import Path
import sys, json, torch

root = Path(sys.argv[1])
n = int(sys.argv[2])
case = root / f"export/tp{n}-sync-100"
first = json.loads((case / "small-padded/first.json").read_text())[0]
stage, layer, op = first["stage"], first["layer"], first["op"]
ids = {}
for rec in sorted(
    json.loads((case / "runs.json").read_text()),
    key=lambda x: (Path(x["path"]).parent / "client-status.json").stat().st_mtime,
):
    if rec["probed"] and rec["deep"] and rec["exit"] == 0:
        ids[("upstream-" if rec["source"].startswith("704") else "") + rec["role"]] = (
            Path(rec["path"])
        )


def bits(x):
    assert x.dtype == torch.bfloat16
    return x.contiguous().view(torch.int16)


def mismatches(a, b):
    return int((bits(a) != bits(b)).sum())


out = []
for rank in range(n):
    target = 6 if n == 2 else 3
    tensors = {
        role: torch.load(
            d / f"s{stage}-r{rank}.pt", weights_only=False, map_location="cpu"
        )["taps"]
        for role, d in ids.items()
    }

    def rows(role, op):
        return tensors[role][f"{layer}/{op}"][:target]

    prev = "mlpblend.pair0" if n == 2 else "o_proj.out"
    base = rows("small", op)
    ref = rows("padded", op)
    large = rows("large", op)
    mask = bits(base) != bits(ref)
    out.append(
        dict(
            rank=rank,
            shape=list(base.shape),
            stage=stage,
            layer=layer,
            op=op,
            difference_locations=torch.nonzero(mask).tolist(),
            input_equal_all_arms=all(
                torch.equal(rows(role, prev), rows("small", prev)) for role in tensors
            ),
            small_padded=mismatches(base, ref),
            small_large=mismatches(base, large),
            large_padded=mismatches(ref, large),
            maps_match=bool(torch.equal(mask, bits(base) != bits(large))),
            affected_values_match=bool(
                torch.equal(ref[mask].view(torch.int16), large[mask].view(torch.int16))
            ),
            upstream_small_matches=mismatches(rows("upstream-small", op), base) == 0,
            upstream_large_matches=mismatches(rows("upstream-large", op), large) == 0,
        )
    )
(case / "first-operator-triangle.json").write_text(json.dumps(out) + "\n")
