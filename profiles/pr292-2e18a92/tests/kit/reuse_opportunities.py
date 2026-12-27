"""Classify audited Core transitions. Use physical layout, never the HTTP request count."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from collect import save


def load(p):
    return json.loads(p.read_bytes())


def analyze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    arm_totals, families, cases, transitions = [], [], [], []
    for arm in "ACX":
        folder = root / ("audit-" + arm)
        combined = defaultdict(list)
        for f in sorted(folder.glob("routes-*-0.json")):
            key = f.stem[7:-2]
            work = load(f)
            other = load(folder / f"routes-{key}-1.json")
            proof = load(folder / f"hits-{key}.json")
            assert len(work) == len(other) == proof[0]["total"] == proof[1]["total"]
            core_by_kind = defaultdict(list)
            for i, (w,v) in enumerate(zip(work,other,strict=True)):
                for k in ("op","kind","depth","rows","t","explicit","tokens","pos","width","mode","reuse"):
                    assert w[k] == v[k], (arm,key,i,k)
                if w["op"] != "core":
                    assert not w["reuse"]
                    continue
                if "geom" not in w:
                    assert w["kind"] == "decode" and "geom" not in v
                else:
                    assert w["geom"] == v["geom"]
                prev = work[i-1] if i else None
                same = bool(prev and prev.get("geom") and prev["geom"] == w.get("geom") and prev["width"] == w["width"])
                bridged = bool(prev and prev["op"]=="prelude" and prev["explicit"] and w["reuse"])
                assert not w["reuse"] or (not w["prepared"] and not v["prepared"] and w["matched"])
                row = dict(arm=arm,work=key,group=i,kind=w["kind"],depth=w["depth"],mode=w["mode"],
                           width=w["width"],tokens=w["t"],rows=w["rows"],reuse=int(w["reuse"]),
                           prep_calls=len(w["prepared"]),same_geometry=int(same),bridge=int(bridged),
                           previous_op=prev and prev["op"], previous_type=prev and prev["kind"],
                           previous_width=prev and prev["width"])
                core_by_kind[w["kind"]].append(row)
                combined[w["kind"]].append(row)
                if w["kind"]!="decode":
                    transitions.append(row)
            for kind, rows in sorted(core_by_kind.items()):
                m = dict(arm=arm,work=key,kind=kind,core=len(rows),
                         reused=sum(x["reuse"] for x in rows),bridged=sum(x["bridge"] for x in rows),
                         prep_calls=sum(x["prep_calls"] for x in rows),
                         same_as_previous=sum(x["same_geometry"] for x in rows) if kind!="decode" else None)
                assert all(v["reused"].get(kind,0)==m["reused"] for v in proof)
                for depth in (0,1,2):
                    m["total_"+str(depth)] = sum(x["depth"]==depth for x in rows)
                    m["reused_"+str(depth)] = sum(x["reuse"] for x in rows if x["depth"]==depth)
                cases.append(m)
        assert combined
        for kind, rows in sorted(combined.items()):
            for bucket in (["all"] if kind=="decode" else ["all", "same", "changed"]):
                sub = [x for x in rows if bucket=="all" or x["same_geometry"]==int(bucket=="same")]
                if not sub:
                    continue
                families.append(dict(arm=arm,kind=kind,against_prev=bucket,core=len(sub),
                                reused=sum(x["reuse"] for x in sub),bridged=sum(x["bridge"] for x in sub),
                                prep_calls=sum(x["prep_calls"] for x in sub)))
        arm_totals.append(dict(arm=arm,core=sum(len(rows) for rows in combined.values()),
                              reused=sum(x["reuse"] for rows in combined.values() for x in rows)))
    for name, vals in (("per-arm",arm_totals),("by-kind",families),("by-case",cases),("transitions",transitions)):
        save(out/(name+".csv"),vals)


if __name__ == "__main__":
    analyze(*map(Path,sys.argv[1:]))

