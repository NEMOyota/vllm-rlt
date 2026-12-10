"""Re-execute the layer-6 message controller on authentic tensors gathered at the boundary."""

from pathlib import Path
import json, sys, torch
from vllm.models.inkling2.nvidia.ops.loop import pair_rms_norm, blend_rms_norm

root = Path(sys.argv[1])
droot = root / "runs"
n = 2


def role(want):
    for p in sorted(
        droot.glob("natural-tp2-*/*/data/s38-r0.pt"), key=lambda p: -p.stat().st_mtime
    ):
        argv = json.load(open(p.parent.parent / "argv.json"))
        if "DEEP=1" not in argv or "TRACE_LAYER=1" not in argv:
            continue
        large = "EXACT_LARGE=1" in argv
        arm = "C" if "-C-" in str(p) else "U" if "-U-" in str(p) else "B"
        if (("L" if large else arm) == want) and arm != "U":
            return p.parent
    raise RuntimeError("missing " + want)


paths = {c: role(c) for c in ["B", "C", "L"]}


def delta(a, b):
    x = a.float() - b.float()
    return dict(
        neq=int((a != b).sum()),
        max_abs=float(x.abs().max()),
        mean_abs=float(x.abs().mean()),
    )


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


reports = []
for rank in range(n):
    w = load(paths["B"] / f"controller-{rank}.pt")
    down = w["down"][3:4].cuda()
    up = w["up"][3:4].cuda()
    norm = w["norm"].reshape(1, -1).cuda()
    seen = {}
    oracle = {}
    for name, path in paths.items():
        raw = load(path / f"s38-r{rank}.pt")["taps"]
        t = {k.split("/")[-1]: v for k, v in raw.items() if k.startswith("6/")}
        oracle[name] = t
        dest = t["mlpblend.dest0"].unsqueeze(0).cuda()
        msg = t["mlpblend.msg0"].unsqueeze(0).cuda()

        def op():
            p = pair_rms_norm(dest, msg)
            h = torch.bmm(p, down.transpose(1, 2))
            g = torch.bmm(h, up.transpose(1, 2), out_dtype=torch.float32)
            return {
                "mlpblend.pair0": p[0],
                "mlpblend.down0": h[0],
                "mlpblend.gain0": g[0],
                "mlpblend.out0": blend_rms_norm(dest, msg, g, norm, 1e-6)[0],
            }

        eager = op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = op()
        for mode in ("eager", "graph"):
            for rep in range(3):
                if mode == "graph":
                    graph.replay()
                    o = captured
                else:
                    o = op()
                rr = {k: v.cpu()[:6] for k, v in o.items()}
                seen[name, mode] = rr
                reports.append(
                    dict(
                        rank=rank,
                        arm=name,
                        mode=mode,
                        rep=rep,
                        vs_model={
                            k: delta(v, t[k][:6]) for k, v in rr.items() if k in t
                        },
                    )
                )
    for a, b in [("B", "C"), ("B", "L"), ("C", "L")]:
        for mode in ["eager", "graph"]:
            reports.append(
                dict(
                    rank=rank,
                    pair=a + b,
                    mode=mode,
                    input={
                        k: delta(oracle[a][k][:6], oracle[b][k][:6])
                        for k in ["mlpblend.dest0", "mlpblend.msg0"]
                    },
                    op={
                        k: delta(v, seen[b, mode][k]) for k, v in seen[a, mode].items()
                    },
                )
            )
(root / "replay-blend.json").write_text(json.dumps(reports, indent=2))
