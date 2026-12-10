import json, sys, zipfile, io
from pathlib import Path
import numpy as np, torch

root = Path(sys.argv[1])
n = int(sys.argv[2])
case = f"tp{n}-sync-100"
stage, layer = (38, 6) if n == 2 else (174, 0)
routes = json.load(open(root / "paths.json"))[case]
res = []
for arm, hp in zip("BC", routes):
    for p in sorted(
        root.glob(f"runs/natural-tp{n}-{arm}-sync-100-*/*/data/s{stage}-r0.pt")
    ):
        args = json.load(open(p.parent.parent / "argv.json"))
        if (
            "TRACE_LAYER=1" not in args
            or "EXACT_LARGE=1" in args
            or "DEEP=1" not in args
        ):
            continue
        for rank in range(n):
            d = p.parent
            s = next(
                json.loads(l)
                for l in (d / f"stages-{rank}.jsonl").read_text().splitlines()
                if json.loads(l)["stage"] == stage
            )
            taps = torch.load(
                d / f"s{stage}-r{rank}.pt", map_location="cpu", weights_only=False
            )["taps"]
            with zipfile.ZipFile(Path(hp) / f"padRecovery-states-r{rank}.npz") as z:
                for row, (rid, pos, count, depth, pref) in enumerate(s["rows"]):
                    member = int(rid.split("qualC8s")[-1].split("-")[0])
                    for stream in ("conv2", "conv3"):
                        name = (
                            f"8-{pos}-{s['op']}-{depth}"
                            + (f"-row{member}" if member else "")
                            + f":layer{layer}.{stream}.npy"
                        )
                        if name not in z.namelist():
                            continue
                        x = (
                            taps[f"{layer}/{stream}.reduced"][row]
                            .float()
                            .contiguous()
                            .numpy()
                            .flatten()
                        )
                        y = np.load(io.BytesIO(z.read(name))).flatten()
                        assert x.shape == y.shape
                        res.append(
                            dict(
                                arm=arm,
                                rank=rank,
                                attempt=d.parent.name,
                                key=name,
                                member=member,
                                stage=stage,
                                neq=int((x.view("u4") != y.view("u4")).sum()),
                                max_abs=float(np.abs(x - y).max()),
                            )
                        )
        break
(root / "export" / case / "historical-current-state-check.json").write_text(
    json.dumps(res, indent=2)
)
print("equal", sum(r["neq"] == 0 for r in res), "of", len(res))
