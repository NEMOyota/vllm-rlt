from pathlib import Path
import json, sys, collections

r = Path(sys.argv[1])
n = int(sys.argv[2])
count = collections.Counter()
for p in r.glob(f"runs/natural-tp{n}-*/*/client-status.json"):
    v = json.loads(p.read_text())
    args = json.load(open(p.parent / "argv.json"))
    if (
        v.get("client_exit") != 0
        or not v["execution_source"].startswith("8388")
        or "TRACE_LAYER=0" not in args
        or not (p.parent / "data/stages-0.jsonl").exists()
    ):
        continue
    count[
        "L384"
        if n == 2 and "EXACT_LARGE=1" in args
        else "L100"
        if "EXACT_LARGE=1" in args
        else "C"
        if "-C-" in str(p)
        else "B"
    ] += 1
print(
    " ".join(
        k + ":0"
        for k in ("B", "L384" if n == 2 else "L100", "C")
        for _ in range(max(0, 3 - count[k]))
    )
)

if n == 2 and not list(r.glob("runs/natural-tp2-B-sync-384-*/*/data/controller-0.pt")):
    print("L384:1")
