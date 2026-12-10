from pathlib import Path
import sys, json, hashlib
import torch

root = Path(sys.argv[1])
n = int(sys.argv[2])
d = {}
for arm in "BC":
    files = list(
        root.glob(f"runs/natural-tp{n}-{arm}-sync-100-*/*/data/victim-recovered-0.pt")
    )
    if not files:
        continue
    p = files[0].parent
    d[arm] = {}
    for rank in range(n):
        x = torch.load(
            p / f"victim-recovered-{rank}.pt", weights_only=False, map_location="cpu"
        )
        span = x["rows"][x["victim"]]
        d[arm][rank] = dict(
            run=p.parent.name,
            pos=x["pos"],
            victim=span[0],
            readmission=json.load(open(p / f"readmit-{rank}.json")),
            page_ids=x["pages"],
            valid={
                k: {
                    "dtype": str(v.dtype),
                    "shape": list(v.shape),
                    "sha256": hashlib.sha256(
                        v.contiguous().view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                }
                for k, v in x["values"].items()
            },
        )
summary = {}
if set(d) == {"B", "C"}:
    for rank in range(n):
        a, b = d["B"][rank], d["C"][rank]
        assert a["pos"] == b["pos"] and len(a["valid"]) == len(b["valid"]) == 96
        summary[rank] = {
            "position": a["pos"],
            "owners": 96,
            "different": [k for k, v in a["valid"].items() if v != b["valid"][k]],
        }
(root / f"export/tp{n}-sync-100/recovery-live.json").write_text(
    json.dumps(dict(arms=d, summary=summary), indent=2)
)
print(summary)
