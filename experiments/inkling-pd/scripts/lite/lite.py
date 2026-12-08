"""Gate 5 Lite on the pinned 6351043 harness. All artifacts belong to one new run."""
import csv
import io
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import requests
from bench import run_one
from gate5_compare import gpu_window
from gate5_read import read_delta
from qualification import ARM_ROUTES, Unobserved, atomic, check_session, read, replay, services, summarize

out = Path(__file__).resolve().parent
matrix = read(out / "GATE5-LITE-MATRIX.json")
args = SimpleNamespace(port=20780, diag_bytes=2 << 30, fixed_bytes=8 << 30)
rows = {}
route = matrix["route"]

def log(message):
    print(datetime.now().astimezone().isoformat(), message, flush=True)

def request(session, arm, length, count, index=0):
    p, d, root = session
    mode, backend = ARM_ROUTES[route[arm]]
    return run_one(p, d, root, mode, [(100 + j) % 10000 for j in range(length)],
                   count, index, tp=1, backend=backend)

def metrics(url):
    reply = requests.get(url + "/metrics", timeout=10)
    reply.raise_for_status()
    return reply.text

def transfer(before, after, session_dir, offset, arm, completed):
    try:
        return dict(source="D Prometheus", **read_delta(before, after, completed))
    except Unobserved:
        if arm != "C":
            raise
    with (session_dir / "decode.log").open("rb") as f:
        f.seek(offset)
        events = [json.loads(line.split(b"Inkling NIXL transfer stats ", 1)[1]) for line in f
                  if b"Inkling NIXL transfer stats " in line]
    sizes = [v for e in events for v in e["bytes_transferred"]]
    times = [v for e in events for v in e["transfer_duration"]]
    if len(sizes) != completed or len(times) != completed or not all(v > 0 for v in sizes + times):
        raise Unobserved(f"observed {len(sizes)} / {completed} D READs")
    return dict(source="D production transfer stats", completed_transfers=len(sizes),
                transfer_duration_s=sum(times), transferred_bytes=sum(sizes))

def measure(job, session, session_dir):
    p, d, root = session
    arm = job["arm"]
    path = out / "windows" / job["id"]
    path.mkdir(parents=True)
    manifest = matrix["manifests"][job["manifest"]]
    client = SimpleNamespace(p=p, d=d, root=root, arm=route[arm], workers=manifest["workers"],
                             rate=0., seed=manifest["seed"])
    is_nixl = arm in ("C", "D")
    if is_nixl:
        before = metrics(d)
        (path / "d-start.prom").write_text(before)
        offset = (session_dir / "decode.log").stat().st_size
    output = io.StringIO()
    start = time.time_ns()
    try:
        failures = replay(manifest["requests"], client, run_one, output)
    finally:
        end = time.time_ns()
        (path / "requests.jsonl").write_text(output.getvalue())
    atomic(path / "wall-clock.json", dict(start_ns=start, end_ns=end,
           utc_offset_s=int(datetime.now().astimezone().utcoffset().total_seconds())))
    s = summarize(path / "requests.jsonl")
    s["legacy_arm"], s["arm"] = s.pop("arm"), arm
    s["gpu"] = gpu_window(path, session_dir)
    s["resources"] = {f.name:read(f) for f in session_dir.glob("*-resources.json")}
    if is_nixl and s["completed"]:
        deadline = time.monotonic() + 12
        while True:
            after = metrics(d)
            (path / "d-end.prom").write_text(after)
            try:
                s["nixl"] = transfer(before, after, session_dir, offset, arm, s["completed"])
                break
            except Unobserved as exc:
                if time.monotonic() >= deadline:
                    s["nixl_missing"] = str(exc)
                    break
                time.sleep(.5)
    atomic(path / "summary.json", s)
    if failures:
        raise RuntimeError(f"{job['id']} failed requests: {failures}")
    return s

def report():
    with (out / "windows.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["window","arm","requests","failures","output_tok_s","req_s"] +
                   [name+"_"+q+"_ms" for name in ["ttft","tpot","e2e","itl"] for q in ("p50","p95")] +
                   ["nixl_bytes","nixl_read_seconds","gpu_json","actual_kv_json"])
        for key, s in rows.items():
            nx=s.get("nixl", {})
            w.writerow([key, s["arm"], s["planned"], s["failures"], s["completed_output_tokens_s"],
                        s["completed_requests_s"]] +
                       [s[name][q]*1000 for name in ["ttft_s","tpot_s","e2e_completed_s","itl_s"] for q in ("p50","p95")] +
                       [nx.get("transferred_bytes"),nx.get("transfer_duration_s"),json.dumps(s["gpu"]),json.dumps(s["resources"])])
    table = ["| Shape | Concurrency | A tok/s | B tok/s | C tok/s | D tok/s | B/A | C/B | C/D | C/A |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for shape in ("short","prefill","decode"):
        for c in (4,8):
            def avg(a):
                keys=[f"{a}-{shape}-C{c}-r{i}" for i in (1,2)]
                if all(k in rows for k in keys):
                    return statistics.mean(rows[k]["completed_output_tokens_s"] for k in keys)
            vals=[avg(a) for a in "ABCD"]
            ratios=[vals[i]/vals[j] if vals[i] and vals[j] else None for i,j in [(1,0),(2,1),(2,3),(2,0)]]
            table.append("| "+" | ".join([shape,str(c)]+[f"{v:.2f}" if v else "—" for v in vals+ratios])+" |")
    (out/"REPORT.md").write_text("# Gate 5 Lite\n\nCompleted windows: "+str(len(rows))+
        "/48. Throughput is the arithmetic mean of two independent timed windows. "+
        "A uses one GPU. Each PD arm uses two. TTFT includes the first user-visible token.\n\n"+
        "\n".join(table)+"\n\nPer-window metrics and effective capacities: windows.csv. Raw evidence: windows/ and services/.\n")

def main():
    native = list(read(out/"smoke-D/native-startup.json").values())
    if len(native)!=1 or native[0]["status"]!="PASS":
        raise RuntimeError("native smoke missing")
    smoke = read(out/"smokes.json") if (out/"smokes.json").is_file() else {"D":"PASS"}
    for arm in "ABC":
        if smoke.get(arm)=="PASS" and len(read(out/"smokes"/arm/"request.json")["tokens"])==8:
            continue
        args.port=21000 + 10*"ABC".index(arm)
        log("starting smoke "+arm)
        path=out/"smokes"/arm
        path.mkdir(parents=True)
        with services(route[arm], path, args) as session:
            result=request(session,arm,128,8)
            atomic(path/"request.json",result)
        smoke[arm]="PASS"
        atomic(out/"smokes.json",smoke)
    for arm in "CDAB":
        args.port=22400 + 10*"CDAB".index(arm)
        log("starting timed service "+arm)
        service_dir=out/"services"/arm
        service_dir.mkdir(parents=True)
        with services(route[arm],service_dir,args) as session:
            if arm == "C":
                offset = (service_dir/"decode.log").stat().st_size
                before = metrics(session[1])
            for i,(n,k) in enumerate(matrix["warmup"]):
                request(session,arm,n,k,i)
            atomic(service_dir/"warmup.json",matrix["warmup"])
            if arm == "C":
                proof=transfer(before, metrics(session[1]), service_dir, offset, arm, len(matrix["warmup"]))
                atomic(service_dir/"warmup-reads.json",proof)
            for job in matrix["jobs"]:
                if job["arm"]!=arm:
                    continue
                log("start "+job["id"])
                rows[job["id"]]=measure(job, session, service_dir)
                report()
                log(f"{len(rows)}/48 {job['id']} {rows[job['id']]['completed_output_tokens_s']:.2f} tok/s")
        check_session(service_dir,dict(arm=route[arm]))
    assert len(rows)==48
    log("finished")

if __name__ == "__main__":
    main()
