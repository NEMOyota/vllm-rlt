"""Execute isolated Gate 3/4 requests and decide from persisted evidence."""
import hashlib
import json
import os
import socket
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


ARMS=("original","zero","pattern","effective_control")
BOUNDARIES=(513,511,512,15,16,17,63,64,65)


class Unobserved(RuntimeError):
    pass


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def entries(folder):
    return sorted((json.loads(line) for p in folder.glob("events-*.jsonl")
                   for line in p.read_text().splitlines()),key=lambda x:x["ns"])


def verify_pages(folder, src, dst, rid):
    if src.keys()!=dst.keys() or not src:
        raise AssertionError("physical map keys differ")
    expected=Counter()
    for k,s in src.items():
        d=dst[k]
        if (s["bytes"],s["sha"])!=(d["bytes"],d["sha"]):
            raise AssertionError(f"whole page mismatch {k}")
        expected[s["id"],d["id"]]+=1
    rows=[r for r in entries(folder) if r.get("rid")==rid]
    actual=Counter()
    for r in rows:
        if r["event"]=="handle":
            actual.update(zip(r["remote"],r["local"],strict=True))
    telemetry=[r for r in rows if r["event"]=="telemetry"]
    if (expected!=actual or sum(r["bytes"] for r in telemetry)!=sum(x["bytes"] for x in src.values())
            or sum(r["count"] for r in telemetry)!=sum(expected.values())):
        raise AssertionError("native descriptor pairs, byte or descriptor count differs")
    if any(n!=1 for n in expected.values()): raise AssertionError("duplicate physical descriptor pair")
    keys={(s["id"],dst[k]["id"]):k for k,s in src.items()}
    ordered=[keys[a,b] for r in rows if r["event"]=="handle" for a,b in zip(r["remote"],r["local"],strict=True)]
    capture={role:[dict(table[k],group=int(k.split("/")[0])) for k in ordered]
             for role,table in (("source",src),("destination",dst))}
    (folder/"recorded-map.json").write_text(json.dumps(capture))


def boundary(p,d,root,out,length,arm=None,evidence=None):
    from bench import run_one
    from check import pairwise,rpc,wait_for_idle
    import shutil
    prompt=[(i*17)%10000+100 for i in range(length)]
    for name in ("ref","src","dst"):
        (root/name).mkdir()
    try:
        rpc(p,"ref",length)
        try:
            reference=run_one(p,d,root,"single",prompt,5,0)["tokens"]
        finally:
            rpc(p,"off")
        forced=None if arm else reference
        rpc(p,"src",length,forced)
        rpc(d,"dst",length,forced,arm)
        try:
            observed=run_one(p,d,root,"pd",prompt,5,0,backend="nixl",tp=1)["tokens"]
        finally:
            rpc(p,"off")
            rpc(d,"off")
        natural=observed if arm else run_one(p,d,root,"pd",prompt,5,0,backend="nixl",tp=1)["tokens"]
        (out/"tokens.json").write_text(json.dumps(dict(reference=reference,free=natural)))
        rows=pairwise(root,length,1,evidence)
        (out/"comparison.json").write_text(json.dumps(rows))
        for role in ("ref","src"):
            rid0=read(root/role/"blocks-0.json")["request"]
            covered={}
            for line in (root/role/"spans-0.jsonl").read_text().splitlines():
                event=json.loads(line)
                for span in event["spans"]:
                    if span["request"]==rid0 and span["prefill"]:
                        key=(event["op"],span["depth"] if event["op"]=="CORE" else 0)
                        covered.setdefault(key,[]).append((span["start"],span["end"]))
            if set(covered)!={("PRELUDE",0),("CODA",0),*(("CORE",i) for i in range(3))}:
                raise AssertionError("incomplete prefill span or pass evidence")
            for intervals in covered.values():
                end=0
                for left,right in sorted(intervals):
                    if left!=end or not left<right<=length: raise AssertionError("prefill span gap or overlap")
                    end=right
                if end!=length: raise AssertionError("incomplete prompt")
        physical=[read(root/n/"physical.json") for n in ("src","dst")]
        rid=read(root/"dst/blocks-0.json")["request"]
        verify_pages(out,*physical,rid)
        canary=read(out/"canary-0.json")
        expected={str(v["id"]):[v["storage"],v["offset"],v["bytes"]] for v in physical[1].values()}
        if canary["before"]["targets"] != expected:
            raise AssertionError("canary exclusions differ from native destination descriptors")
        if (canary["request"]!=rid or not canary["done"] or not canary["remapped_page_pairs"]
                or canary["before"]!=canary["after"] or not canary["before"]["bytes"]):
            raise AssertionError("invalid canary")
        if len(rows)!=101 or any(r.get("ref_p_effective") or r.get("p_d_full") for r in rows):
            raise AssertionError("effective or transported bits differ")
        if arm not in ("effective_control",) and (
                reference!=natural or any(not r["exact"] for r in rows if r["kind"]=="logits")):
            raise AssertionError("logits or free generation differs")
        if not arm and not all(r["exact"] for r in rows):
            raise AssertionError("formal state comparison failed")
        wait_for_idle([p,d])
    finally:
        for n in ("ref","src","dst"):
            if (root/n).exists():
                shutil.copytree(root/n,out/n)


def consumer_coverage(events):
    stages={("PRELUDE",0):range(6),("CODA",2):range(18,24),
            **{("CORE",p):range(6,18) for p in range(3)}}
    observed=set()
    for e in events:
        stage=(e["op"],e["depth"])
        if stage not in stages or stage in observed:
            raise Unobserved("missing, repeated or unexpected pass")
        observed.add(stage)
        wanted={(i,f"model.layers.{i}.conv_state"+(f".pass{stage[1]}" if stage[0]=="CORE" and stage[1] else ""),s)
                for i in stages[stage] for s in range(4)}
        if {tuple(x) for x in e.get("consumers",[])}!=wanted:
            raise Unobserved(f"incomplete consumed owner/stream set at {stage}")
        if not {owner for _,owner,_ in wanted}.issubset(e["states"]):
            raise Unobserved(f"consumer has no witnessed Short Conv owner at {stage}")
        streams = ("key_cache", "value_cache", "2", "3")
        expected_outputs = {(str(i), streams[s]) for i, _, s in wanted}
        actual_outputs = {tuple(name.split("/")[:2]) for name, _ in e["outputs"]}
        if actual_outputs != expected_outputs:
            raise Unobserved(f"incomplete consumer output capture at {stage}")
    sequence=[(e["op"],e["depth"]) for e in events]
    if sequence != [("PRELUDE",0),("CORE",0),("CORE",1),("CORE",2),("CODA",2)]:
        raise Unobserved("missing or out-of-order Core pass or outer stage")


def verify_probe(folders):
    from safetensors import safe_open
    from state_contract import compare_state
    import numpy as np
    base=Path(folders[0])
    if len(folders)!=4:
        raise Unobserved("four perturbations required")
    def operators(path):
        events=[json.loads(s) for s in path.read_text().splitlines()]
        consumer_coverage(events)
        result=[(e["op"],e["depth"],name,value) for e in events for name,value in e["outputs"]]
        for value in {r[3] for r in result}:
            if sha(path.parent/"operator-bits"/(value+".bin"))!=value:
                raise AssertionError("operator capture corrupted")
        if not result or not {"PRELUDE","CORE","CODA"} <= {r[0] for r in result}:
            raise Unobserved("missing operator/pass outputs")
        return result
    orig=operators(base/"dst/operators.jsonl")
    for folder,arm in zip(folders,ARMS,strict=True):
        folder=Path(folder)
        if read(folder/"case.json")["arm"]!=arm:
            raise ValueError("wrong perturbation identity")
        if read(base/"dst/blocks-0.json")["blocks"]!=read(folder/"dst/blocks-0.json")["blocks"]:
            raise Unobserved("initial block table changed across variants")
        if read(base/"src/owners-0.json")!=read(folder/"src/owners-0.json"):
            raise AssertionError("owner metadata changed")
        meta=read(folder/"src/owners-0.json")
        with safe_open(base/"src/pages.0.safetensors",framework="pt") as a, safe_open(
                folder/"src/pages.0.safetensors",framework="pt") as b:
            if set(a.keys())!=set(b.keys()) or len(a.keys())!=96:
                raise ValueError("incomplete baseline")
            for k in a.keys():
                x,y=a.get_tensor(k),b.get_tensor(k)
                if compare_state(x,y,y,meta[k]["ranges"])["ref_p_effective"]:
                    raise AssertionError("starting model state changed")
        recorded=read(folder/"comparison.json")
        if len(recorded)!=101 or any(r.get("p_d_full") or r.get("ref_p_effective") for r in recorded):
            raise AssertionError("invalid pre-intervention comparison")
        canary=read(folder/"canary-0.json")
        if not canary["done"] or not canary["before"]["bytes"] or canary["before"]!=canary["after"]:
            raise AssertionError("missing completed READ isolation evidence")
        ops=operators(folder/"dst/operators.jsonl")
        if arm!="original" and not any(json.loads(s)["changed"] for s in (folder/"dst/operators.jsonl").read_text().splitlines()):
            raise Unobserved("perturbation wrote no different bits")
        if [r[:3] for r in orig]!=[r[:3] for r in ops]:
            raise Unobserved("dispatch or observed layer changed")
        if arm=="effective_control":
            if orig==ops:
                raise Unobserved("effective control did not reach monitored output")
        else:
            if ops!=orig or read(folder/"tokens.json")!=read(base/"tokens.json"):
                raise AssertionError("padding changed model output")
            for i in range(512,517):
                key=Path("src" if i==512 else "dst")/f"logits-0-{i}.npy"
                x,y=(np.load(root/key,allow_pickle=False) for root in (base,folder))
                if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
                    raise AssertionError("padding changed logits")


def cancel_inflight(p,d,root,out,length=513):
    from bench import generate,run_one
    from check import wait_for_idle
    prompt=[(i*17)%10000+100 for i in range(length)]
    ticket=uuid.uuid4().hex
    tag = "qualcancel" + ticket
    (root/ticket).mkdir()
    (out/("cancel-"+ticket+".json")).write_text(json.dumps(dict(prompt_length=length,tag=tag,ticket=ticket)))
    try:
        params={"rlt_pd_ticket":ticket}
        first=[]
        generate(p,prompt,1,params,[],first)
        ep=urlsplit(d)
        body=json.dumps(dict(model="inkling",prompt=prompt+first,max_tokens=5,temperature=0,
                             stream=True,vllm_xargs=params,request_id=tag)).encode()
        (root/"arm-cancel").write_text(tag)
        with socket.create_connection((ep.hostname,ep.port),timeout=15) as sock:
            sock.sendall((f"POST /v1/completions HTTP/1.1\r\nHost: {ep.netloc}\r\nContent-Type: application/json\r\n"
                          f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()+body)
            end=time.monotonic()+15
            while not (root/"native-proc").exists():
                if time.monotonic()>=end:
                    raise Unobserved("READ never observed in progress")
                time.sleep(.0002)
        (root/"client-closed").touch()
    finally:
        import shutil
        wait_for_idle([p,d])
        shutil.rmtree(root/ticket)
    ev=entries(out)
    matches=[r for r in ev if r.get("ticket")==ticket and r["role"]=="decode"]
    if len(matches)!=1:
        raise AssertionError("ambiguous canceled request")
    rid=matches[0]["rid"]
    rows=[r for r in ev if r.get("rid")==rid]
    abort=[r for r in rows if r["event"]=="finish_request" and r.get("status")=="FINISHED_ABORTED"]
    if not abort or not any(r["event"]=="proc_after_close" and r["sample_start_ns"]>=abort[0]["ns"] for r in rows):
        raise Unobserved("no real PROC sampled after scheduler accepted cancellation")
    if any(r["event"]=="admit" for r in rows):
        raise AssertionError("canceled request decoded")
    expect=run_one(p,d,root,"single",prompt,5,0)["tokens"]
    if expect!=run_one(p,d,root,"pd",prompt,5,0,backend="nixl",tp=1)["tokens"]:
        raise AssertionError("successor corrupted")
    wait_for_idle([p,d])
