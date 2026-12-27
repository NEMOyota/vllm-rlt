"""Preserve the original audit and partition its comparisons by recorded prior execution.

A later operation can have the same shape after different preceding operations.
Never rely on current width alone for state attribution.
"""
from __future__ import annotations

from collections import defaultdict, Counter
from pathlib import Path
import json
import hashlib
import sys
import re
from collect import save, read


def freeze(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True)


def group_size(name):
    m = re.fullmatch(r'm(\d+)-\d+', name)
    if m:
        return int(m[1]) + 1
    if name == "edge" or name.startswith("p"):
        return 1
    return 1024


def index(steps, name):
    groups = defaultdict(list)
    fields = {}
    wave = None
    for ix, q in enumerate(steps):
        g = q.get("geom")
        if g:
            active = {int(row[0]) // group_size(name) for row in g}
            assert len(active) == 1
            wave = next(iter(active))
        assert wave is not None
        if q.get("logit_ids"):
            assert all(int(k) // group_size(name) == wave for k in q["logit_ids"])
        # Retain graph hit, descriptor and the recorded request geometry. Different
        # amounts of CPU preparation/fast-path selection are the intervention.
        sig = {k:q.get(k) for k in ("op", "depth", "kind", "width", "t", "tokens", "pos",
                                     "geom", "graphs", "explicit", "logit_ids")}
        groups[wave].append(sig)
        j = len(groups[wave]) - 1
        def record(ref, kind, stamp):
            key = (ref,kind)
            assert key not in fields, (name, key)
            fields[key] = (wave, j, ix, stamp, q["op"], q["depth"], q["width"], q["t"])
        if g and "states" in q:
            ref = freeze([q["op"],q["depth"],g,q["width"]])
            for k in ("positions","hidden"):
                if k in q:
                    record(ref,k,q[k])
            for k, value in q["states"].items():
                record(ref,k,(value["mask"], value["value"]))
        if "logit_hashes" in q:
            ref = freeze([q["logit_ids"],q["pos"],q["tokens"],q["width"]])
            for i,v in enumerate(q["logit_hashes"]):
                record(ref+"-"+str(i),"logits",v)
    return groups,fields


def run(data, folder, before, after):
    folder.mkdir(exist_ok=True,parents=True)
    a,b = data / before, data / after
    recap, rows, mismatches, unseen = [], [], [], []
    for f in sorted(a.glob("routes-*-0.json")):
        w=f.name[7:-7]
        u,v=[read(x/"diag"/(w+".json")) for x in (a,b)]
        assert u["work_sha"] == v["work_sha"]
        by_id = lambda t:{r["index"]:r["ids"] for r in t["raw"]}
        left,right = by_id(u),by_id(v)
        assert left.keys() == right.keys()
        for rank in (0,1):
            (g,x),(h,y)=[index(read(d/f"routes-{w}-{rank}.json"),w) for d in (a,b)]
            assert g.keys()==h.keys()
            first = {}
            for wave,l in g.items():
                r=h[wave]
                nx=next((i for i,(j,k) in enumerate(zip(l,r)) if j!=k), min(len(l),len(r)))
                first[wave]=nx
                ok = l==r
                rec=dict(work=w,rank=rank,wave=wave,steps_left=len(l),steps_right=len(r),
                         leading_identical=nx,all_steps_identical=ok,
                         same_outputs=all(left[i]==right[i] for i in left if i//group_size(w)==wave),
                         first_left=freeze(l[nx]) if nx<len(l) else "",
                         first_right=freeze(r[nx]) if nx<len(r) else "")
                recap.append(rec)
            counts=defaultdict(Counter)
            for key in sorted(x.keys()|y.keys()):
                ref,kind=key
                label=kind.split("/")[-1]
                if key not in x or key not in y:
                    side="left" if key not in x else "right"
                    unseen.append((w,rank,side,label))
                    continue
                m,n=x[key],y[key]
                assert m[0]==n[0]
                wave=m[0]
                matches=m[1]==n[1] and m[1]<first[wave]
                outcome=all(left[i]==right[i] for i in left if i//group_size(w)==wave)
                scope="same" if matches and outcome else "other"
                diff=m[3]!=n[3]
                totals=counts[wave,scope,label]
                totals["checks"]+=1
                totals["diff"]+=int(diff)
                if diff:
                    mismatches.append(dict(work=w,rank=rank,wave=wave,scope=scope,kind=kind,op=m[4],depth=m[5],
                         left_step_0=m[1],right_step_0=n[1],first_geometry_change_0=first[wave],
                         width=m[6],live=m[7],geometry=ref,left=freeze(m[3]),right=freeze(n[3])))
            for (wave,scope,label),cnt in counts.items():
                rows.append(dict(work=w,rank=rank,wave=wave,scope=scope,field=label,**cnt))
    totals=defaultdict(Counter)
    for row in rows:
        totals[row["scope"],row["field"]].update({k:row[k] for k in ("checks","diff")})
    info=[dict(scope=s,field=k,**v) for (s,k),v in sorted(totals.items())]
    for name,tab in (("alignment",recap),("by-wave",rows),("all-differences",mismatches),("totals",info),
                     ("one-sided",[dict(work=w,rank=r,missing=s,kind=k,records=n) for (w,r,s,k),n in Counter(unseen).items()])):
        save(folder/(name+".csv"),tab)
    print(before,after,len(recap),"waves x rank",sum(r["all_steps_identical"] for r in recap),"equal geometries")
    print("Checks and differences",[(r["scope"],r["field"],r["checks"],r["diff"]) for r in info])


if __name__=="__main__":
    data, folder, *pairs = sys.argv[1:]
    for pair in pairs:
        l,r=pair.split(":")
        run(Path(data),Path(folder)/(l+"-vs-"+r),l,r)

