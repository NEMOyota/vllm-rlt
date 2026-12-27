"""Check repeated identical requests in one service, with and without a change in earlier shape."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from itertools import combinations
import sys
from collect import read, save
from trajectory292 import index, group_size


def normalize(path, name, rank, number, width):
    wave = None
    out = []
    for q in read(path / f"routes-{name}-{rank}.json"):
        if "geom" in q:
            wave = q["geom"][0][0] // width
        if wave != number:
            continue
        for row in q.get("geom",[]):
            row[0] -= number*width
        if "logit_ids" in q:
            q["logit_ids"] = [i-number*width for i in q["logit_ids"]]
        out.append(q)
    group, fields = index(out,name)
    return group[0],fields


def run(base, folder):
    rows = []
    for name in ("m1-511","m1-512","m1-513","m1-2048","m7-512"):
        size = group_size(name)
        for r in (0,1):
            inventory = {}
            hashes = set()
            for arm in ("A","C","X"):
                d = base / ("audit-"+arm)
                record = read(d / "diag" / (name+".json"))
                hashes.add(record["work_sha"])
                assert len(record["raw"])==size*2
                for n in (0,1):
                    inventory[arm+str(n)] = (*normalize(d,name,r,n,size),
                         {q["index"]%size:q["ids"] for q in record["raw"] if q["index"]//size==n})
            assert len(hashes)==1
            for l,rgt in combinations(inventory,2):
                x,a,u = inventory[l]
                y,b,v = inventory[rgt]
                assert u.keys()==v.keys()
                ix = next((i for i, (s,t) in enumerate(zip(x,y)) if s!=t), min(len(x),len(y)))
                tally = Counter()
                for key in a.keys() & b.keys():
                    f,h = a[key],b[key]
                    tally["paired"] += 1
                    tally["changed"] += f[3]!=h[3]
                    if f[1]==h[1] and f[1]<ix:
                        tally["prefix"]+=1
                        tally["before"]+=f[3]!=h[3]
                    if key[1]=="logits":
                        tally["paired_logits"]+=1
                        tally["diff_logits"]+=f[3]!=h[3]
                rows.append(dict(work=name,rank=r,left=l,right=rgt,shape_match=x==y,
                    first_geometry_change_0=ix if x!=y else "", tokens_different=sum(u[i]!=v[i] for i in u),
                    matched_fields=tally["paired"],changed=tally["changed"],same_prefix=tally["prefix"],
                    changed_same_prefix=tally["before"],paired_logits=tally["paired_logits"],
                    changed_logits=tally["diff_logits"]))
    save(folder/"within-and-across-repeats.csv",rows)
    print(len(rows),"wave comparisons",sum(r["shape_match"] for r in rows),"same",
          sum(r["changed_same_prefix"] for r in rows),"differences within equal prefixes")
    for row in rows:
        if row["rank"]==0 and row["left"][0]==row["right"][0]:
            print(row["work"],row["left"][0],row["shape_match"],row["first_geometry_change_0"],
                  row["tokens_different"],row["changed"],row["changed_logits"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
