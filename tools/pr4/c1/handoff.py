"""Analyze first-Decode graph launch and linked kernels in both profiler modes."""
import csv
import gzip
import json
import sys
from pathlib import Path
from analyze import read, table, union, length

def measure(job):
    path, rf = job
    rank = rf["rank"]
    k = read(path/"context.json")
    summary = read(path/"passed.json")
    clock = read(path/"clock.json")["events"]
    marks = {key: [v for v in clock if v[0] == key] for key in ("schedule","mp_submit","consume","commit")}
    idx = summary["first_decode"]
    assert idx in (5,40)
    t0 = marks["consume"][idx-1][1]
    pre = marks["schedule"][idx][4]
    core = marks["schedule"][idx+1][4]
    is_g2 = k["arm"] == "G2"
    assert [pre["committed"],pre["pending"]] == ([0,1] if is_g2 else [1,0])
    assert [core["committed"],core["pending"]]==[1,0]
    assert marks["schedule"][idx+1][1] >= marks["commit"][0][2]
    assert (marks["mp_submit"][idx][1]<t0)==is_g2
    row = dict(work=k["key"][:2],arm=k["arm"],mode=k["mode"],rank=rank,
               prelude_pending=pre["pending"],mp_prelude_us=(marks["mp_submit"][idx][1]-t0)/1e3,
               token_commit_end_us=(marks["commit"][0][2]-t0)/1e3,
               mp_core0_us=(marks["mp_submit"][idx+1][1]-t0)/1e3)
    with gzip.open(path/rf["file"],"rt") as fp:
        trace = json.load(fp)
    dt = (trace["baseTimeNanoseconds"]-t0)/1e3
    events = [q for q in trace["traceEvents"] if q.get("ph")=="X"]
    workers = sorted([x for x in events if x.get("cat")=="user_annotation" and x["name"].startswith("pr4/")],key=lambda e:e["ts"])
    assert len(workers)==summary["steps"]
    runtimes = [x for x in events if x.get("cat") in ("cuda_runtime","cuda_driver")]
    kernels = [x for x in events if x.get("cat")=="kernel"]
    assert len(kernels)==rf["kernels"]
    for stage,j in (("coda",idx-1),("prelude",idx),("core0",idx+1)):
        w=workers[j]
        assert w["name"].split("/")[2]==stage.rstrip("0")
        calls=[v for v in runtimes if v["tid"]==w["tid"] and (w["ts"]<=v["ts"]<w["ts"]+w["dur"])]
        gl=[v for v in calls if v["name"]=="cudaGraphLaunch"]
        assert len(gl)>=1
        graphids={v["args"]["correlation"] for v in gl}
        ids={v["args"]["correlation"] for v in calls if "correlation" in v.get("args",{})}
        ks=[v for v in kernels if v["args"].get("correlation") in ids]
        gks=[v for v in ks if v["args"].get("correlation") in graphids]
        assert ks and gks
        row.update({
            stage+"_worker_us":(int(w["name"].split("/")[-1])-t0)/1e3,
            stage+"_graph_calls":len(gl),
            stage+"_first_graph_api_us":min(v["ts"] for v in gl)+dt,
            stage+"_kernel_events":len(ks),
            stage+"_linked_graph_kernels":len(gks),
            stage+"_first_kernel_us":min(v["ts"] for v in ks)+dt,
            stage+"_last_kernel_end_us":max(v["ts"]+v["dur"] for v in ks)+dt,
            stage+"_first_graph_kernel_us":min(v["ts"] for v in gks)+dt,
            stage+"_last_graph_kernel_end_us":max(v["ts"]+v["dur"] for v in gks)+dt,
        })
    for name in ("prelude","core0"):
        for key in ("kernel","graph_kernel"):
            row["coda_to_"+name+"_"+key+"_us"]=row[name+"_first_"+key+"_us"]-row["coda_last_kernel_end_us"]
    row["prelude_to_core0_us"]=row["core0_first_kernel_us"]-row["prelude_last_kernel_end_us"]
    return row

if __name__=="__main__":
    root,output=map(Path,sys.argv[1:3])
    jobs=[]
    for mode in ("ops","full"):
        for case in ("W1","W3"):
            for arm in ("F","G2"):
                p=root/("audit-"+arm)/(case+mode)
                jobs.extend((p,r) for r in read(p/"passed.json")["ranks"])
    assert len(jobs)==16
    if "--parallel" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(measure,jobs))
    else:
        rows=list(map(measure,jobs))
    output.mkdir(parents=True,exist_ok=True)
    table(output/"handoff.csv",rows)
    print("Verified first-Decode conditions and graph correlations on",len(rows),"traces")
