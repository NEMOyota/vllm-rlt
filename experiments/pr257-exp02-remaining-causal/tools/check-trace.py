from pathlib import Path
import sys, json

root, history = map(Path, sys.argv[1:])
cases = {}
for d in root.glob("runs/*/*/data"):
    paths = list(d.glob("stages-*.jsonl"))
    if not paths:
        continue
    n = len(paths)
    argv = json.load(open(d.parent / "argv.json"))
    test = "EXACT_LARGE=1" in argv
    arm = "large" if test else "padded" if "-C-" in str(d) else "small"
    case = f"tp{n}-sync-100"
    hdir = history / case / ("C" if arm == "padded" else "B") / "data"
    if not hdir.exists():
        continue
    cert = []
    for i in range(n):
        tl = d / f"timeline-{i}.json"
        if not tl.exists():
            continue
        trace = json.load(open(tl))
        hist = [
            v[3]
            for v in json.load(open(hdir / f"padRecovery-rank{i}.json"))["rows"]
            if v[2] == "stage" and v[3][1]
        ]

        def sig(rows):
            return [[s[0].split("qualC8s")[-1].split("-")[0], *s[1:]] for s in rows]

        eq = [
            op == h[0]
            and sig(rows) == sig(h[1])
            and w == (h[2] or sum(s[2] for s in rows))
            for (op, rows, w), h in zip(trace, hist)
        ]
        cert.append(
            dict(
                rank=i,
                n=len(trace),
                same=sum(eq),
                first_mismatch=next((j for j, x in enumerate(eq) if not x), None),
            )
        )
    cases[d.parent.name] = dict(arm=arm, diagnostic_controls=test, trajectory=cert)
print(json.dumps(cases, indent=2))
