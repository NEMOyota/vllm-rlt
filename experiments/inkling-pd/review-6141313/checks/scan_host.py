from pathlib import Path
import hashlib,csv,sys,json,re,io,gzip,collections
stats=collections.Counter()
matchcounts=collections.Counter()
rows=[]
alerts=[]
patterns={'device_shm_path':rb'/dev/shm(?:/[^ "\n]+)?', 'possible_python_name':rb'\bpsm_[a-z0-9]{8}\b', 'semaphore_name':rb'(?:\bsem\.mp-|/mp-)[a-z0-9_\-]{8}', 'named_shm':rb'(?:shm|shared_memory)_name[=:" ]+[^\s,]+','unlink_error':rb'(?:resource_tracker.*[Nn]o such file|shm_unlink.*[Ee]rror)'}
patterns={k:re.compile(v) for k,v in patterns.items()}
def scan(fp):
    traces=fp.name.endswith('.gz')
    if traces: f=gzip.open(fp,'rb')
    else: f=fp.open("rb")
    prev=b""
    size=0
    with f:
        while True:
            seg=f.read(524288)
            if not seg:break
            data=prev+seg;size+=len(seg)
            for k,pat in patterns.items():
                if pat.search(data):
                    matchcounts[k]+=1
                    if len(alerts)<8:alerts.append([k,fp.name,pat.search(data).group()[:75].decode('ascii','replace')])
            prev=seg[-128:]
    stats["trace_files" if traces else 'text_files']+=1
    stats["scanned_bytes"]+=size
    if fp.suffix!='.log':return
    s=fp.read_text(errors="replace")
    stats['service_or_driver_logs']+=1
    shared=re.findall(r'(\d+) leaked shared_memory objects',s)
    sem=re.findall(r'(\d+) leaked semaphore objects',s)
    if fp.name in ('P.log','D.log'):
        short=str(fp).split('runs/')[-1] if 'runs/' in str(fp) else str(fp)
        case='main' if fp.parts[0]=='unpacked' else fp.parts[1]
        side=fp.stem
        group=fp.parent.name
        if group=="lifecycle":group=fp.parent.parent.name if fp.parent.parent.name in ('ipc','tcp') else 'cancelIPC'
        rows.append(dict(run=case,arm=group,role=side,file_sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),tracker_shm_at_exit=list(map(int,shared)),tracker_semaphores_at_exit=list(map(int,sem)),force_kill_log_lines=sum('force killing' in l for l in s.splitlines()),unlinks_failed=sum('resource_tracker' in l and 'No such file' in l for l in s.splitlines())))
for base in (Path('unpacked'),Path('supplemental')):
    for fp in sorted(base.rglob('*')):
        if not fp.is_file():continue
        if fp.suffix in ('.tgz','.npy','.tar'):
            stats['duplicate_packages_or_numeric_arrays_excluded']+=1
            continue
        scan(fp)
print(json.dumps(dict(files=stats,matches={k:matchcounts.get(k,0) for k in patterns},examples=alerts,servers=rows),indent=1))
