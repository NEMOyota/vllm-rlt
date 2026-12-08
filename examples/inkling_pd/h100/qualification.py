"""Resumable single-node qualification. Run from the frozen candidate checkout."""
import argparse
from datetime import datetime
import hashlib
import json
import os
import statistics
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TOOLS=ROOT/"round3-design"
sys.path.insert(0,str(TOOLS))
from qualification_cases import ARMS, BOUNDARIES, Unobserved, boundary, cancel_inflight, entries, read, sha, verify_probe
from matrix import cells
from service_case import ARM_ROUTES,make_plan,replay
from service_report import summarize

BASE="54949126123abd0bf77f7aa2338062550bb10318"
CONFIG="89650f69a824ff354a3d70476c6eb6e09162ed0f5515d9f6e5f5953a44e87ed7"
AZURE=HERE/"azure-frozen.json"


def jobs(gate,profile):
    if gate=="native-startup": return [dict(kind="native_startup")]
    if gate=="startup": return [dict(kind="startup")]
    if gate=="history": return [dict(kind="history")]
    if gate=="audit-pair":
        return [dict(kind="service",budget="equal_memory",arm="D",rep=1,shape="short",c=4,audit=a) for a in ("off","on")]
    if gate=="gate3":
        return [dict(kind="probe",arm=a,length=513) for a in ARMS]+[
            dict(kind="boundary",length=n) for n in (*BOUNDARIES,32)]
    if gate=="gate4":
        return [dict(kind=x) for x in ("lifecycle","max_one","cancel_inflight")]
    if gate=="nixl":
        return sorted([dict(kind="wire",kib=k,count=n,layout=l,reuse=r)
                for k in (24576,135168) for n,l in [(1,"contiguous"),(k//256,"contiguous"),
                (k//256,"scattered"),(k//256,"eight"),(k//256,"recorded")] for r in (False,True)],key=lambda j:j["layout"]=="recorded")
    if profile=="Full":
        return [dict(kind="service",budget=b,rep=r,arm=a,shape={"128/128":"short","4096/128":"prefill",
                "1024/512":"decode","mixed":"mixed"}[s],c=c) for suite,_,b,r,a,s,c,*_ in cells() if suite=="gate5"]
    matrix = read(ROOT/"GATE5-MATRIX-V2.json")["jobs"]
    if gate == "gate5-reference":
        return [dict(r, arm="A") for r in matrix if r["arm"] == "E"]
    return matrix


def atomic(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2))
    os.replace(temp,path)


def identity(job):
    return "-".join(str(x) for x in job.values())


def freeze(args):
    hashes=read(HERE/"version-lock.json")
    for name,val in hashes.items():
        if sha(ROOT/name)!=val:
            raise ValueError(f"version drift: {name}")
    return dict(base=BASE,tool_lock=sha(HERE/"version-lock.json"),requests=args.requests,
                port=args.port,diag_bytes=args.diag_bytes,fixed_bytes=args.fixed_bytes,
                mode="mock" if args.mock else "hardware",model=CONFIG)


def preflight():
    import torch
    import vllm
    import vllm_rlt
    from importlib.metadata import version
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices)!=2 or any("H100" not in d for d in devices) or not all(
            torch.cuda.can_device_access_peer(i,1-i) for i in (0,1)):
        raise RuntimeError("two peer-accessible H100 GPUs required")
    if sha(Path(os.environ["MODEL_DIR"])/"config.json")!=CONFIG or version("nixl")!="1.5.2":
        raise RuntimeError("model or NIXL version mismatch")
    model=Path(os.environ["MODEL_DIR"]).resolve()
    venv=Path(sys.prefix).resolve()
    if model.is_relative_to(Path("/workspace")) or venv.is_relative_to(Path("/workspace")):
        raise ValueError("diagnostic model and interpreter must use local SSD")
    for line in (HERE/"model-sha256.txt").read_text().splitlines():
        expected,relative=line.split(maxsplit=1)
        if sha(model/relative)!=expected: raise ValueError("model file mismatch: "+relative)
    for name,digest in read(HERE/"installed-lock.json").items():
        pkg,rel=name.split("/",1)
        base=Path((vllm if pkg=="vllm" else vllm_rlt).__file__).parent
        if sha(base/rel)!=digest:
            raise RuntimeError(f"installed source differs: {name}")
    topo=subprocess.check_output(["nvidia-smi","topo","-m"],text=True)
    if not all(any(t.startswith("NV") for t in line.split()[1:3]) for line in topo.splitlines()
               if line.startswith(("GPU0","GPU1"))):
        raise RuntimeError("NVLink topology required")
    if not (vllm.__version__.startswith("0.35.0rc0") and torch.__version__.split("+")[0]=="2.14.0"):
        raise ValueError("vLLM or PyTorch version differs from freeze")
    return dict(devices=devices,gpu_uuids=subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).splitlines(),topology=topo,vllm=vllm.__version__,torch=torch.__version__,
                cuda=torch.version.cuda,model=str(Path(os.environ["MODEL_DIR"]).resolve()))


def valid(row, checked_sessions=None):
    if not row or row["status"]!="PASS": return False
    folder=Path(row["folder"])
    if row.get("job",{}).get("kind")=="service":
        session=Path(row.get("session",""))
        manifest=session/"sealed.json"
        if not manifest.is_file() or not row.get("seal") or sha(manifest)!=row["seal"]: return False
        cache_key = (session, row["seal"])
        if checked_sessions is None or cache_key not in checked_sessions:
            matches = inventory(session) == read(manifest)
            if checked_sessions is not None:
                checked_sessions[cache_key] = matches
        else:
            matches = checked_sessions[cache_key]
        if not matches: return False
    return intact(folder,row["artifacts"])


def inventory(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in folder.rglob("*") if p.is_file() and p!=folder/"sealed.json"}


def intact(folder, hashes):
    return bool(hashes) and all((folder/p).is_file() and sha(folder/p)==v for p,v in hashes.items())


def required(out,stage):
    manifest=read(out/(stage+".json"))
    expected=jobs(stage,"Core")
    checked_sessions = {}
    if not all(valid(manifest.get(identity(j)), checked_sessions) for j in expected):
        raise Unobserved(stage+" evidence incomplete or altered")
    return manifest


def folders(out):
    rows=read(out/"gate3.json")
    targets=[rows[identity(dict(kind="probe",arm=a,length=513))] for a in ARMS]
    if not all(map(valid,targets)): raise Unobserved("incomplete perturbation evidence")
    return [Path(r["folder"]) for r in targets]


@contextmanager
def services(arm,path,args,diagnostic=None,budget="equal_memory",audit=False):
    log=os.environ.get("RLT_ROUND4_PORT_LOG")
    if not log:
        with _services(arm,path,args,diagnostic,budget,audit) as session:
            yield session
        return
    from round4_ports import record, service_ports, wait_free
    wait_free(log,args.port,arm,"before",path)
    try:
        with _services(arm,path,args,diagnostic,budget,audit) as session:
            record(log,service_ports(args.port,arm),"listening",path)
            yield session
    finally:
        wait_free(log,args.port,arm,"after",path)


@contextmanager
def _services(arm,path,args,diagnostic=None,budget="equal_memory",audit=False):
    from run import ready,serve,launch
    from check import rpc
    import socket
    path.mkdir(exist_ok=True)
    peers=[]
    audit=bool(diagnostic) or audit
    launched={}
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="inkling-qual-") as tmp, ExitStack() as stack:
        root=Path(tmp)
        env=dict(RLT_QUAL_SESSION="1",RLT_QUAL_AUDIT=str(int(audit)),RLT_QUAL_TRACK_PAGES="1" if diagnostic else "0",
                 RLT_QUAL_CANCEL_TEST="1" if diagnostic=="life" else "0",
                 RLT_QUAL_POOL_BYTES=str(args.diag_bytes) if diagnostic else str(args.fixed_bytes) if budget=="fixed_kv" else "")
        from unittest.mock import patch
        stack.enter_context(patch.dict(os.environ,env))
        launch(stack,["nvidia-smi","--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                      "--format=csv","-lms","250"],path/"gpu.csv",os.environ)
        mode=dict(A="single",B="dual",C="tmpfs",D="nixl",E="native_nixl")[arm]
        timers=stack.enter_context(ThreadPoolExecutor(2))
        def readiness(url,proc,start):
            ready(url,proc)
            return time.monotonic()-start
        ready_times={}
        for i,role in enumerate(("prefill",) if arm=="A" else ("prefill","decode")):
            port=args.port+i
            for num in ([port,port+100] if arm in ("D","E") else [port]):
                with socket.socket() as probe: probe.bind(("127.0.0.1",num))
            launched[port]=time.monotonic()
            proc=serve(stack,role,mode,1,str(i),root,path,port,bool(diagnostic),False,gate=diagnostic)
            url=f"http://127.0.0.1:{port}"
            peers.append((url,proc))
            ready_times[url]=timers.submit(readiness,url,proc,launched[port])
        native_devices = set()
        for url,proc in peers:
            elapsed=ready_times[url].result()
            import requests
            port=int(url.rsplit(":",1)[1])
            role="prefill" if port==args.port else "decode"
            if arm == "E":
                from gate5_read import check_native_identity
                native_identity, = rpc(url, method="native_batch_identity")
                atomic(path/(role+"-native-identity.json"), native_identity)
                check_native_identity(native_identity)
                device_uuid = native_identity.get("gpu_uuid")
                if not device_uuid or device_uuid in native_devices:
                    raise Unobserved("native 1P1D requires distinct physical GPUs")
                native_devices.add(device_uuid)
            cfg,=rpc(url,method="qualification_resources")
            metrics=requests.get(url+"/metrics",timeout=10)
            metrics.raise_for_status()
            cap=set(re.findall(r'kv_cache_size_tokens="(\d+)"',metrics.text))
            if len(cap)!=1: raise Unobserved("missing effective KV token capacity")
            cfg.update(tokens=int(cap.pop()),ready_seconds=elapsed,device=port-args.port)
            atomic(path/(role+"-resources.json"),cfg)
            if cfg["role"]!=role or min(cfg["blocks"],cfg["tokens"],cfg["allocated_bytes"])<=0 or not cfg["groups"]:
                raise Unobserved("incomplete per-role cache geometry")
            if budget=="fixed_kv" and (cfg["configured_bytes"]!=args.fixed_bytes or cfg["extensible"]):
                raise AssertionError("effective fixed cache budget differs")
            if arm=="D" and audit:
                hook, = rpc(url,bool(diagnostic),method="start_audit")
                if hook["role"] != role or not hook["api"] or not hook["native_worker"]:
                    raise Unobserved("missing native worker audit hook")
                atomic(path/(role+"-hooks.json"), hook)
        yield peers[0][0],peers[-1][0],root


def lifecycle(kind,p,d,root,out):
    import requests
    def snapshot():
        result=[]
        for url in (p,d):
            r=requests.post(url+"/collective_rpc",json=dict(method="resource_snapshot",args=[]),timeout=20)
            r.raise_for_status(); result.extend(r.json()["results"])
        return result
    before=snapshot()
    if len(before)!=2 or any(any(row.values()) for row in before): raise Unobserved("dirty initial native resources")
    from bench import run_one
    from check import correctness,wait_for_idle
    if kind=="lifecycle":
        correctness(p,d,root,1,out,"life")
    elif kind=="max_one":
        ids=list(range(100,132))
        expected=run_one(p,d,root,"single",ids,1,0)["tokens"]
        result=run_one(p,d,root,"pd",ids,1,0,backend="nixl",tp=1)
        if result["tokens"]!=expected: raise AssertionError("first token mismatch")
        (out/"max-one.json").write_text(json.dumps(result))
    else:
        attempts=[]
        for trial,length in enumerate((513,513,513,2048,4096)):
            # Markers belong to this disposable diagnostic instance and a single attempt.
            for marker in ("arm-cancel","native-proc","client-closed"):
                (root/marker).unlink(missing_ok=True)
            try:
                cancel_inflight(p,d,root,out,length)
            except Unobserved as exc:
                attempts.append(dict(trial=trial,length=length,status="UNOBSERVED",reason=str(exc)))
                wait_for_idle([p,d])
            else:
                attempts.append(dict(trial=trial,length=length,status="OBSERVED"))
                break
            finally:
                atomic(out/"inflight-attempts.json",attempts)
        else:
            raise Unobserved("no confirmed native overlap after short and extended prompts")
    wait_for_idle([p,d])
    ids=list(range(103,142))
    if run_one(p,d,root,"single",ids,5,0)["tokens"]!=run_one(p,d,root,"pd",ids,5,0,backend="nixl",tp=1)["tokens"]:
        raise AssertionError("post-fault successor differs")
    wait_for_idle([p,d])
    after=snapshot()
    atomic(out/"resources.json",dict(before=before,after=after))
    if after!=before: raise AssertionError("native resource leak")
    audit_lifecycle(entries(out))


def audit_lifecycle(events):
    requests=[x for x in events if x["event"]=="request" and x.get("ticket")]
    if not requests: raise Unobserved("missing lifecycle events")
    for req in requests:
        rows=[x for x in events if x.get("rid")==req["rid"] and x["role"]==req["role"]]
        releases=[x for x in rows if x["event"]=="released"]
        if len(releases)!=1: raise AssertionError("missing or duplicate request release")
        end=releases[0]["ns"]
        if req["role"]=="prefill":
            if not any(x["event"]=="finished_sending" and x["ns"]<=end for x in rows):
                raise Unobserved("missing source lease retirement")
        acquire=[r["blocks"] for r in rows if r["event"]=="acquire"]
        retire=[r["blocks"] for r in rows if r["event"]=="retire"]
        if acquire!=retire or any(r["event"]=="late_completion" for r in rows):
            raise AssertionError("unbalanced lease or late completion")
        for x in rows:
            if x["event"]=="submit":
                states=[v for v in rows if v.get("transfer")==x["transfer"] and v["event"]=="state"]
                if not any(v["state"] in ("DONE","ERR") and v["ns"]<=end for v in states):
                    raise AssertionError("page released before transfer terminal state")
            if x["event"]=="admit" and req["role"]=="decode" and not any(
                    v["event"]=="finished_recving" and v["ns"]<=x["ns"] for v in rows):
                raise AssertionError("early decode admission")


def check_session(folder, job):
    """Reject truncated shared sessions even on their first successful run."""
    roles = ("prefill",) if job["arm"] == "A" else ("prefill", "decode")
    audited = job.get("audit") == "on"
    required_files = ["gpu.csv", "warmup.json"]
    for role in roles:
        required_files.extend([f"{role}.log", f"{role}-resources.json", f"{role}-launch.json"])
        launch = read(folder/f"{role}-launch.json")
        argv = launch["argv"]
        if job["arm"] == "E":
            required_files.append(f"{role}-native-identity.json")
            cfg = json.loads(argv[argv.index("--kv-transfer-config")+1])
            kv_role = "kv_producer" if role == "prefill" else "kv_consumer"
            if (launch["plugins"] or "--scheduler-cls" in argv or cfg["kv_connector"] != "NixlConnector"
                    or cfg["kv_role"] != kv_role or cfg["kv_load_failure_policy"] != "fail"):
                raise ValueError("unexpected native NIXL launch")
        elif (argv[argv.index("--scheduler-cls")+1] == "audit.AuditScheduler") != audited:
            raise ValueError("recorded scheduler differs from planned audit mode")
        if audited:
            required_files.append(f"{role}-hooks.json")
    if any(not (folder/f).is_file() or not (folder/f).stat().st_size for f in required_files):
        raise Unobserved("incomplete shared service launch, resources, logs or warmup")
    if audited:
        raw = entries(folder)
        if {r["role"] for r in raw} != set(roles) or not any(r["event"]=="telemetry" for r in raw):
            raise Unobserved("missing raw audit logs from one or both roles")
    elif any(folder.glob("events-*.jsonl")):
        raise AssertionError("unexpected per-request audit in formal session")


def audit_comparison(rows):
    off,on = [rows[identity(j)] for j in jobs("audit-pair","Core")]
    plans = []
    samples = []
    tokens = []
    for row in (off, on):
        path = Path(row["folder"])
        with (path/"requests.jsonl").open() as stream:
            plan = json.loads(next(stream))
            del plan["start_monotonic_ns"]
            plans.append(plan)
            tokens.append({r["index"]:r["tokens"] for r in map(json.loads,stream) if r["kind"]=="request"})
        samples.append(read(path/"summary.json"))
    if plans[0]!=plans[1] or read(Path(off["session"])/"warmup.json")!=read(Path(on["session"])/"warmup.json"):
        raise AssertionError("audit comparison workloads differ")
    if off["session"]==on["session"]:
        raise AssertionError("audit controls must use independent service starts")
    for role in ("prefill","decode"):
        configs = [read(Path(r["session"])/(role+"-resources.json")) for r in (off,on)]
        for cfg in configs:
            cfg.pop("ready_seconds")
        if configs[0]!=configs[1]:
            raise Unobserved("actual capacity differs between audit controls")
    return dict(off=samples[0],on=samples[1],tokens_equal=tokens[0]==tokens[1],
                throughput_ratio=samples[1]["completed_output_tokens_s"]/samples[0]["completed_output_tokens_s"])


def check_fixed_sessions(rows):
    common=None
    sessions={(Path(r["session"]),r["job"]["arm"]) for r in rows.values() if r["job"]["budget"]=="fixed_kv" and r["job"]["arm"] != "E"}
    for session,arm in sessions:
        for role in (("prefill",) if arm=="A" else ("prefill","decode")):
            f=session/(role+"-resources.json")
            cfg=read(f)
            signature=[cfg[k] for k in ("configured_bytes","allocated_bytes","blocks","tokens","groups","extensible")]
            if common is None: common=signature
            elif common!=signature: raise AssertionError(f"fixed KV geometry/budget differs in {f}")
    if not common: raise Unobserved("no effective fixed capacity evidence")


def measure(job,session,path,service_dir,args,out):
    from bench import run_one
    p,d,root=session
    seed=1729+job["rep"]
    shape=job["shape"]
    rate=0.
    if job["arm"] == "E" or args.gate == "gate5-reference":
        # Reuse D's actual on-disk dispatch plan, including its measured open-loop calibration.
        d_job = dict(job, arm="D")
        row = read(out/"gate5.json").get(identity(d_job))
        if not row or row["status"] != "PASS":
            raise Unobserved("missing matched D request manifest")
        request_log = Path(row["folder"])/"requests.jsonl"
        if sha(request_log) != row["artifacts"].get("requests.jsonl"):
            raise Unobserved("altered D request manifest")
        with request_log.open() as stream:
            manifest = json.loads(next(stream))
        if manifest["seed"] != seed or manifest["workers"] != job["c"]:
            raise ValueError("matched D request conditions differ")
        plan, rate = manifest["requests"], manifest["rate"]
    elif shape=="azure":
        plan=read(AZURE)["requests"]
        rate=1.0  # service_case schedules these fixed timestamps, without resampling.
    else:
        if shape.startswith("open-"):
            previous=read(out/"gate5.json")
            samples=[read(Path(v["folder"])/"summary.json")["completed_requests_s"]
                     for v in previous.values() if v["job"].get("arm")=="B" and v["job"]["shape"]=="short"
                     and v["job"]["c"]==8 and valid(v)]
            if not samples: raise Unobserved("missing B C8 calibration")
            rate=statistics.median(samples)*{"open-low":.5,"open-knee":1.,"open-high":1.1}[shape]
            shape="short"
        plan=make_plan(shape,args.requests,rate,seed)
    a=SimpleNamespace(p=p,d=d,root=root,arm=job["arm"],workers=job["c"],rate=rate,seed=seed)
    import requests
    def metrics(when):
        for role,url in (("p",p),("d",d)):
            res=requests.get(url+"/metrics",timeout=10)
            res.raise_for_status()
            (path/f"{role}-{when}.prom").write_text(res.text)
    metrics("start")
    wall_start_ns = time.time_ns()
    with (path/"requests.jsonl").open("x") as f:
        failures=replay(plan,a,run_one,f)
    wall_end_ns = time.time_ns()
    metrics("end")
    atomic(path/"wall-clock.json", dict(start_ns=wall_start_ns, end_ns=wall_end_ns,
                                       utc_offset_s=int(datetime.now().astimezone().utcoffset().total_seconds())))
    summary=summarize(path/"requests.jsonl")
    atomic(path/"summary.json",summary)
    if job["arm"] in ("D", "E") and not failures:
        from gate5_read import read_delta
        try:
            summary["native_nixl"] = read_delta(
                (path/"d-start.prom").read_text(), (path/"d-end.prom").read_text(), summary["completed"]
            )
        except Unobserved as exc:
            summary["native_nixl_unobserved"] = str(exc)
            atomic(path/"summary.json",summary)
            if job["arm"] == "E":
                raise
        atomic(path/"summary.json",summary)
    if job.get("audit")=="on":
        records=entries(service_dir)
        client=[json.loads(l) for l in (path/"requests.jsonl").read_text().splitlines()]
        joined=[]
        for c in client:
            if c.get("kind")!="request" or not c["ok"]: continue
            ids={r["rid"] for r in records if r.get("ticket")==c["ticket"]}
            events=[r for r in records if r.get("rid") in ids]
            reads=[r for r in events if r["event"]=="telemetry"]
            if len(ids)<2 or not reads: raise Unobserved("missing ticket/transfer correlation")
            joined.append(dict(index=c["index"],ticket=c["ticket"],events=events,bytes=sum(r["bytes"] for r in reads)))
        atomic(path/"joined.json",joined)
    if failures: raise RuntimeError(f"{failures} requests failed")


def execute(args):
    planned=jobs(args.gate,args.profile)
    frozen=freeze(args)
    if args.dry_run:
        print(json.dumps(dict(frozen=frozen,jobs=planned)));return
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if not args.mock:
        frozen["runtime"]=preflight()
    import filelock
    with filelock.FileLock(str(out/"runner.lock"),timeout=0), ExitStack() as held:
        lock=out/"frozen.json"
        if lock.exists() and read(lock)!=frozen: raise ValueError("run configuration changed")
        atomic(lock,frozen)
        plan_path=out/(args.gate+"-plan.json")
        if plan_path.exists() and read(plan_path)!=planned: raise ValueError("stage plan changed; choose another output")
        atomic(plan_path,planned)
        dependencies={}
        divergent=[]
        if args.gate=="history":
            manifest=read(out/"gate4.json")
            failed=manifest["lifecycle"]
            if failed["status"]!="FAIL": raise ValueError("requires a failed lifecycle attempt")
            for f in sorted(Path(failed["folder"]).glob("natural-c*.json")):
                if sha(f)!=failed["artifacts"].get(f.name): raise ValueError("altered natural results")
                if any(not row["equal"] for row in read(f)): divergent.append(f)
            if not divergent: raise Unobserved("no saved natural generation divergence")
            dependencies["failed_attempt"]=failed["folder"]
        if args.gate == "gate5-reference":
            required(out, "gate5")
            dependencies["gate5"] = sha(out/"gate5.json")
        if args.gate == "gate5":
            required(out, "native-startup")
            dependencies["native-startup"] = sha(out/"native-startup.json")
        if args.gate=="gate3" and not args.mock:
            required(out,"startup")
            dependencies["startup"]=sha(out/"startup.json")
        evidence = out
        prior = getattr(args, "prior_qualification", None)
        if prior:
            evidence = prior.resolve()
            if args.gate != "gate5" or evidence == out:
                raise ValueError("--prior-qualification needs a separate Gate 3/4 evidence directory for gate5")
            source = read(evidence/"frozen.json")
            if (any(source.get(k) != frozen[k] for k in ("base","model","mode","fixed_bytes","diag_bytes"))
                    or source["tool_lock"] not in (frozen["tool_lock"], "532a95844dbcab0a8b99026c1fc57e1aac2576b3580d580ee5a2adca17c02c51")):
                raise ValueError("incompatible prior qualification evidence")
        if args.gate in ("gate4","gate5","audit-pair"):
            required(evidence,"gate3")
            dependencies["gate3"]=sha(evidence/"gate3.json")
        if args.gate in ("gate5","audit-pair"):
            required(evidence,"gate4")
            dependencies["gate4"]=sha(evidence/"gate4.json")
        file=out/(args.gate+".json")
        rows=read(file) if file.exists() else {}
        current=None
        checked_sessions={}
        session_folder=None
        def finalize():
            nonlocal current,session_folder
            if session_folder is None: return
            held.close()
            hashes=inventory(session_folder)
            members = [r for r in rows.values() if r.get("session")==str(session_folder)]
            if not args.mock and members and all(r["status"]=="PASS" for r in members):
                job=members[0]["job"]
                try:
                    check_session(session_folder,job)
                except Exception as exc:
                    for row in members:
                        row["status"] = "BLOCKED" if isinstance(exc,Unobserved) else "FAIL"
                        row["session_error"] = str(exc)
                    atomic(file,rows)
                    raise
            atomic(session_folder/"sealed.json",hashes)
            seal=sha(session_folder/"sealed.json")
            for row in rows.values():
                if row.get("session")==str(session_folder): row["seal"]=seal
            atomic(file,rows)
            session_folder=None
            current=None
        for i,job in enumerate(planned):
            key=identity(job)
            deps=dict(dependencies)
            if job["kind"]=="boundary":
                deps.update({a:rows.get(identity(dict(kind="probe",arm=a,length=513)),{}).get("folder") for a in ARMS})
            if rows.get(key,{}).get("deps")==deps and valid(rows.get(key),checked_sessions): continue
            stamp=time.time_ns()
            path=out/args.gate/f"{key}-{stamp}"
            path.mkdir(parents=True)
            atomic(path/"case.json",job)
            start=time.monotonic()
            status="PASS"
            try:
                kind=job["kind"]
                if args.mock and kind!="service":
                    atomic(path/"mock.json",{"executed":key})
                elif kind=="wire":
                    cmd=[sys.executable,str(TOOLS/"nixl_case.py"),"--harness",str(HERE),"--out",str(path/"wire.jsonl"),
                         "--kib",str(job["kib"]),"--count",str(job["count"])]
                    if job["reuse"]: cmd+=["--reuse"]
                    if job["layout"] in ("eight","scattered"): cmd+=["--gaps","--remap"]
                    if job["layout"] in ("eight","recorded"): cmd+=["--regions","8"]
                    if job["layout"]=="recorded":
                        n=32 if job["kib"]==24576 else 513
                        if not (out/"gate3.json").exists(): raise Unobserved("no Gate 3 map evidence")
                        r=read(out/"gate3.json").get(identity(dict(kind="boundary",length=n)))
                        if not valid(r): raise Unobserved("required recorded map missing")
                        cmd+=["--map",str(Path(r["folder"])/"recorded-map.json")]
                    from run import route_env
                    with (path/"driver.log").open("w") as f:
                        subprocess.run(cmd,env=route_env(),stdout=f,stderr=subprocess.STDOUT,check=True)
                    from descriptor_cost import summarize as read_cost
                    atomic(path/"cost.json",list(read_cost(path/"wire.jsonl")))
                elif kind=="service":
                    sk=(job.get("audit","off"),job["arm"],job["budget"],job["rep"] if args.profile=="Full" else job["rep"]==3)
                    if sk!=current:
                        finalize()
                        session_folder=out/(args.gate+"-services")/str(stamp)
                        session_folder.parent.mkdir(exist_ok=True)
                        service_dir=Path(held.enter_context(tempfile.TemporaryDirectory(prefix="inkling-service-ssd-")))
                        held.callback(shutil.copytree,service_dir,session_folder,dirs_exist_ok=True)
                        if args.mock:
                            atomic(service_dir/"mock-launch.json",dict(key=sk))
                            current=sk
                        else:
                            session=held.enter_context(services(job["arm"],service_dir,args,budget=job["budget"],audit=job.get("audit")=="on"))
                            from bench import run_one
                            p,d,root=session
                            mode,backend=ARM_ROUTES[job["arm"]]
                            from service_case import SHAPES
                            warm_shapes=SHAPES["mixed"]
                            for ix,(length,n) in enumerate(warm_shapes):
                                run_one(p,d,root,mode,[(100+j)%10000 for j in range(length)],n,ix,
                                        backend=backend,tp=1)
                            atomic(service_dir/"warmup.json",warm_shapes)
                            current=sk
                    if args.mock: atomic(path/"mock.json",{"executed":key})
                    else: measure(job,session,path,service_dir,args,out)
                elif kind == "native_startup":
                    from gate5_read import smoke
                    import vllm
                    source_root = Path(vllm.__file__).parent
                    expected = read(ROOT/"GATE5-MATRIX-V2.json")["native_source_sha256"]
                    observed = {name: sha(source_root/name) for name in expected}
                    atomic(path/"native-source-sha256.json", observed)
                    if observed != expected:
                        raise Unobserved("native engine source differs: " + ", ".join(
                            name for name in expected if observed[name] != expected[name]))
                    with services("E", path, args) as session:
                        smoke(*session, path)
                elif kind in ("history","startup"):
                    from directed import startup,history_replay,verify_startup_route
                    if kind=="startup":
                        with services("D",path,args,"startup") as session:
                            startup(*session,path)
                        verify_startup_route(path)
                    else:
                        for f in divergent:
                            target=path/f.stem
                            target.mkdir()
                            with services("D",target,args,"history") as session:
                                history_replay(*session,target,f)
                else:
                    diag="boundary" if kind in ("probe","boundary") else "life"
                    evidence=folders(out) if kind=="boundary" else None
                    with services("D",path,args,diag) as (p,d,root):
                        if diag=="boundary": boundary(p,d,root,path,job["length"],job.get("arm"),evidence)
                        else: lifecycle(kind,p,d,root,path)
            except KeyboardInterrupt:
                status="INTERRUPTED"
                raise
            except Exception as exc:
                status="BLOCKED" if isinstance(exc,Unobserved) else "FAIL"
                (path/"error.txt").write_text(__import__("traceback").format_exc())
                if not (args.gate=="nixl" and isinstance(exc,Unobserved)): raise
            finally:
                artifacts={p.relative_to(path).as_posix():sha(p) for p in path.rglob("*") if p.is_file()
                           and "service" not in p.relative_to(path).parts}
                rows[key]=dict(scope=frozen["mode"],status=status,deps=deps,job=job,folder=str(path),seconds=time.monotonic()-start,artifacts=artifacts)
                if job["kind"]=="service" and session_folder is not None:
                    rows[key]["session"]=str(session_folder)
                atomic(file,rows)
                if status!="PASS": finalize()
                remaining=[j for j in planned if rows.get(identity(j),{}).get("status")!="PASS"]
                history={k:[v["seconds"] for v in rows.values() if v["job"]["kind"]==k and v["status"]=="PASS"]
                         for k in {j["kind"] for j in planned}}
                estimates=[statistics.median(history[j["kind"]]) for j in remaining if history[j["kind"]]]
                atomic(out/(args.gate+"-budget.json"),dict(mode=frozen["mode"],remaining=len(remaining),
                       estimated_seconds_for_sampled_cases=sum(estimates),uncalibrated=len(remaining)-len(estimates)))

        finalize()
        if args.gate=="gate5" and not args.mock: check_fixed_sessions(rows)
        if args.gate in ("gate5","gate5-reference") and args.profile == "Core" and not args.mock:
            from gate5_compare import write_report
            write_report(out)
        if args.gate=="audit-pair" and not args.mock:
            atomic(out/"audit-overhead.json", audit_comparison(rows))
        if args.gate=="nixl" and not args.mock:
            pairs=[]
            for j in planned:
                if j["count"]==1: continue
                anchor=dict(j,count=1,layout="contiguous")
                r,b=(rows.get(identity(k)) for k in (j,anchor))
                if not valid(r) or not valid(b): continue
                def hot(case):
                    return next(x for x in read(Path(case["folder"])/"cost.json") if x["phase"]=="hot")
                x,y=hot(r),hot(b)
                pairs.append(dict(job=j,observed_us=x["host_p50_us"],continuous_us=y["host_p50_us"],
                                  delta_us=x["host_p50_us"]-y["host_p50_us"],ratio=x["host_p50_us"]/y["host_p50_us"]))
            atomic(out/"nixl-pairs.json",pairs)
        if any(rows[identity(j)]["status"]!="PASS" for j in planned):
            raise Unobserved("incomplete cases; see stage ledger")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate",choices=["startup","gate3","gate4","gate5","gate5-reference","native-startup","audit-pair","history","nixl"])
    parser.add_argument("--profile",choices=["Core","Full","NIXL-diagnostic"],default="Core")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior-qualification", type=Path, help="read-only compatible Gate 3/4 evidence")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--mock",action="store_true",help="test orchestration without any device")
    parser.add_argument("--port",type=int,default=19780)
    parser.add_argument("--requests",type=int,default=32)
    parser.add_argument("--fixed-bytes",type=int,default=8<<30)
    parser.add_argument("--diag-bytes",type=int,default=2<<30)
    args=parser.parse_args()
    if args.gate in ("gate5-reference", "native-startup") and args.profile != "Core": parser.error("requires Core")
    if (args.gate=="nixl")!=(args.profile=="NIXL-diagnostic"): parser.error("nixl requires NIXL-diagnostic")
    if args.requests<1 or not 0<args.diag_bytes<=4<<30 or args.fixed_bytes<=0: parser.error("invalid budget")
    if os.name=="posix":
        import signal
        def interrupted(signum,frame): raise KeyboardInterrupt("qualification interrupted")
        signal.signal(signal.SIGTERM,interrupted)
    execute(args)


if __name__=="__main__":
    main()
