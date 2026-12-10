from pathlib import Path
import torch, re, json, sys

p = Path(sys.argv[1])
v = torch.load(p / "entry-0.pt", mmap=True, weights_only=False)
rs = v["stage"]["rows"]
gs = json.load(open(p / "ranks.json"))[0]["groups"]
per = []
out = {}
for j, (_, pos, *_) in enumerate(rs):
    pages = set()
    for g in gs:
        name = g["names"][0]
        block = g["block"]
        m = v["meta"][name]
        win = re.search(r"sliding_window=(\d+)", g["params"])
        ix = torch.arange(max(0, pos - int(win[1]) + 1) if win else 0, pos + 1)
        pg = set(m["block_table"][j, ix // block].tolist())
        pages.update(pg)
    per.append(pages)
print(
    json.dumps(
        dict(
            actual_counts=list(map(len, per)),
            union=len(set.union(*per)),
            sum=sum(map(len, per)),
            pool=json.load(open(p / "ranks.json"))[0]["blocks"],
            groups=len(gs),
        )
    )
)
