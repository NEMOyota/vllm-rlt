"""Pair TP ranks by kernel family and in-rank ordinal on a common Kineto wall clock.

A long-running collective may include awaiting the peer. Times describe kernel intervals,
not an isolated network benchmark or a measurement of device-side wait instructions.
"""
from __future__ import annotations
from collections import defaultdict, Counter
import csv, gzip, hashlib, json, re, statistics, sys
from pathlib import Path

from collect import read, save, quant
from trace292 import dur


def family(cat, name):
    if cat == "kernel":
        conv = re.search(r"allReduceConvMixKernel<2, (\d+),", name)
        if conv:
            return "conv_mix_" + conv[1]
        if "mnnvl_allreduce::oneshot" in name:
            return "mnnvl_oneshot"
    if cat in ("cuda_runtime", "cuda_driver"):
        if name == "cudaGraphLaunch":
            return "host_graph"
        if name.startswith("cudaEventSynchronize"):
            return "host_event_sync"
    return None


def scan(path, origin, stop, split):
    with gzip.open(path, "rb") as stream:
        trace = json.load(stream)
    offset = (trace["baseTimeNanoseconds"]-origin)/1e3
    rank = None
    grouped = defaultdict(list)
    calls = []
    for e in trace["traceEvents"]:
        cat = e.get("cat", "")
        name = e.get("name", "")
        if cat == "user_annotation" and name.startswith("pr292/"):
            rank_here = int(name.split("/")[1])
            if rank is None:
                rank = rank_here
            assert rank == rank_here
        if "dur" not in e:
            continue
        key = family(cat, name)
        if key is None:
            continue
        start = offset + e["ts"]
        end = start + e["dur"]
        if start < 0 or start >= stop:
            continue
        tag = hashlib.sha1(name.encode()).hexdigest()[:12]
        stage = "Decode" if start >= split else "Prefill"
        grouped[stage, key].append((start, end, tag))
        if cat == "kernel":
            calls.append((start, tag, stage))
    assert rank in (0, 1)
    for group in grouped.values():
        group.sort()
    return rank, grouped, [(sig,stage) for _,sig,stage in sorted(calls)]


def summarize(base, dst):
    dst.mkdir(parents=True, exist_ok=True)
    stats, totals, timeline = [], [], []
    for arm in "ABCX":
        d=base/("c1-"+arm)
        ev=read(d/"clock-ops.json")["events"]
        ticks=[x for x in ev if x[0]=="schedule"]
        assert len(ticks)==640
        ref=ticks[0][1]
        end=([x for x in ev if x[0]=="consume"][-1][2]-ref)/1e3
        split=([x for x in ev if x[0]=="commit"][0][2]-ref)/1e3
        by_rank={}
        for path in sorted((d/"profile").glob("*.pt.trace.json.gz")):
            r, buckets, signatures = scan(path, ref, end, split)
            by_rank[r]=buckets, signatures
        assert sorted(by_rank)==[0,1]
        same_collective_order = by_rank[0][1] == by_rank[1][1]
        for stage, kind in sorted(by_rank[0][0].keys() | by_rank[1][0].keys()):
            a,b=[by_rank[r][0][stage,kind] for r in (0,1)]
            host=kind.startswith("host")
            record=dict(arm=arm, phase=stage, family=kind,
                        same_collective_order=same_collective_order,
                        count_0=len(a), count_1=len(b))
            moments = {}
            for rank, seq in enumerate((a,b)):
                intervals = [(x, y) for x,y,_ in seq]
                moments[rank] = intervals
                record[f"r{rank}_union_ms"] = dur(intervals)/1000
                record[f"r{rank}_p95_us"] = quant([y-x for x,y in intervals],.95)
            match = (host or same_collective_order) and len(a)==len(b) and a and all(
                x[2]==y[2] for x,y in zip(a,b))
            if match and kind!="host_event_sync":
                starts=[x-u for (x,y,_),(u,v,_) in zip(a,b)]
                finish=[y-v for (x,y,_),(u,v,_) in zip(a,b)]
                record.update(start_signed_median_us=quant(starts,.5), start_signed_mean_us=statistics.mean(starts),
                              start_abs_median_us=quant(list(map(abs,starts)),.5),
                              start_abs_p95_us=quant(list(map(abs,starts)),.95),
                              end_abs_p95_us=quant(list(map(abs,finish)),.95),
                              rank0_later_50us=sum(z>50 for z in starts),rank1_later_50us=sum(z< -50 for z in starts))
                if kind in ("host_graph","mnnvl_oneshot","conv_mix_0"):
                    for ix, ((x,y,_),(u,v,_)) in enumerate(zip(a,b)):
                        timeline.append(dict(arm=arm,phase=stage,family=kind,ordinal=ix,
                                             begin_0_us=x, end_0_us=y, begin_1_us=u, end_1_us=v,
                                             skew_begin_us=x-u, skew_end_us=y-v))
            stats.append(record)
        for rank in (0,1):
            for stage in ("Prefill","Decode"):
                keys=[(stage,k) for k in ("conv_mix_0","mnnvl_oneshot")]
                union=[(x,y) for key in keys for x,y,_ in by_rank[rank][0][key]]
                totals.append(dict(arm=arm,phase=stage,rank=rank,count=len(union),pair_union_ms=dur(union)/1000))
        print(arm, same_collective_order, [(r["family"],r["count_0"],r["count_1"],round(r.get("start_abs_p95_us",0),1),
              round(r["r1_union_ms"],2)) for r in stats if r["arm"]==arm and r["phase"]=="Decode"])
    save(dst/"collectives.csv",stats)
    save(dst/"two-family-union.csv",totals)
    with gzip.open(dst/"matched-intervals.csv.gz","wt",newline="") as f:
        writer=csv.DictWriter(f,list(timeline[0]))
        writer.writeheader()
        writer.writerows(timeline)


if __name__=="__main__":
    summarize(*map(Path,sys.argv[1:]))
