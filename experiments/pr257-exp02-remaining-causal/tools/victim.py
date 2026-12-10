from pathlib import Path
import sys, json, zipfile, re, hashlib

root = Path(sys.argv[1])
routes = json.load(open(sys.argv[2]))
for case in ("tp2-sync-100", "tp4-sync-100", "tp2-async-100", "tp4-async-168"):
    out = {}
    for rank in range(int(case[2])):
        arms = []
        for d in map(Path, routes[case]):
            ev = [
                json.loads(l)
                for l in (d / "natural-preempt.jsonl").read_text().splitlines()
                if "qualC8s" in l
            ]
            st = [
                r
                for r in json.load(open(d / f"padRecovery-rank{rank}.json"))["rows"]
                if r[2] == "stage" and r[3][1]
            ]
            with zipfile.ZipFile(d / f"padRecovery-states-r{rank}.npz") as z:
                available = set(z.namelist())
                result = {}
                for e in ev:
                    rid = e["request"]
                    member = rid.split("qualC8s")[-1].split("-")[0]
                    first = None
                    for i, r in enumerate(st):
                        if r[0] <= e["ts"]:
                            continue
                        for name, pos, c, depth, prefill in r[3][1]:
                            if name != rid or prefill:
                                continue
                            key = f"8-{pos}-{r[3][0]}-{depth}" + (
                                f"-row{member}" if member != "0" else ""
                            )
                            files = sorted(
                                f for f in available if f.startswith(key + ":")
                            )
                            if not files:
                                continue
                            if first is None:
                                first = pos
                            if pos != first:
                                continue
                            # Reject ambiguous duplicate logical samples anywhere in the original trace.
                            occ = sum(
                                1
                                for v in st
                                for s in v[3][1]
                                if s[0] == rid
                                and s[1] == pos
                                and s[3] == depth
                                and not s[4]
                                and v[3][0] == r[3][0]
                            )
                            if occ != 1:
                                continue
                            for f in files:
                                result[f] = [
                                    i,
                                    member,
                                    pos,
                                    hashlib.sha256(z.read(f)).hexdigest(),
                                ]
                arms.append(result)
        common = sorted(arms[0].keys() & arms[1].keys())
        out[rank] = dict(
            keys=len(common),
            match=sum(arms[0][k][3] == arms[1][k][3] for k in common),
            mismatch=[k for k in common if arms[0][k][3] != arms[1][k][3]],
            recorded={k: [a[k][:3] for a in arms] for k in common},
        )
    dest = root / "export" / case
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "victim-first-recorded.json").write_text(json.dumps(out))
    print(case, [(v["match"], v["keys"]) for v in out.values()], flush=True)
