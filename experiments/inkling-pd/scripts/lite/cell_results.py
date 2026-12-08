"""Pool the streamed request latencies, keeping the two measured windows separate for throughput."""
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

root=Path(sys.argv[1])
rows=[]
for arm,shape,c in itertools.product("ABCD",("short","prefill","decode"),(4,8)):
    folders=[root/"windows"/f"{arm}-{shape}-C{c}-r{rep}" for rep in (1,2)]
    if not all((d/"summary.json").exists() for d in folders):
        continue
    summaries=[json.loads((d/"summary.json").read_text()) for d in folders]
    samples=[]
    for d in folders:
        for line in (d/"requests.jsonl").read_text().splitlines():
            record=json.loads(line)
            if record.get("kind")=="request" and record["ok"]:
                samples.append(record)
    rates=[s["completed_output_tokens_s"] for s in summaries]
    row=dict(arm=arm,shape=shape,concurrency=c,planned=sum(s["planned"] for s in summaries),
             failures=sum(s["failures"] for s in summaries),output_toks_s=mean(rates),
             rep1_output_toks_s=rates[0],rep2_output_toks_s=rates[1])
    for key,field in (("ttft","ttft"),("tpot","tpot"),("e2e","service_e2e_s"),("itl","itl")):
        vals=([v for s in samples for v in s["itl"]] if key=="itl" else [s[field] for s in samples])
        row[key+"_p50_ms"],row[key+"_p95_ms"]=np.quantile(np.asarray(vals)*1000,[.5,.95])
    nx=[s.get("nixl") for s in summaries]
    row["nixl_reads"]=sum(v["completed_transfers"] for v in nx) if all(nx) else None
    row["nixl_bytes"]=sum(v["transferred_bytes"] for v in nx) if all(nx) else None
    row["nixl_read_duration_sum_s"]=sum(v["transfer_duration_s"] for v in nx) if all(nx) else None
    for gpu in "01":
        v=[s["gpu"][gpu] for s in summaries]
        row["gpu"+gpu+"_mean_util_pct"]=sum(x["n"]*x["mean_utilization_pct"] for x in v)/sum(x["n"] for x in v)
        row["gpu"+gpu+"_peak_mib"]=max(x["peak_memory_mib"] for x in v)
    for role in ("prefill","decode"):
        caps=[s["resources"].get(role+"-resources.json") for s in summaries]
        if caps[0]!=caps[1]: raise ValueError("KV resource drift")
        row[role+"_kv_tokens"]=caps[0]["tokens"] if caps[0] else None
        row[role+"_kv_blocks"]=caps[0]["blocks"] if caps[0] else None
    rows.append(row)
if rows:
    with (root/"cells.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
