"""Isolate simultaneous instances by physical CPU core, and log actual overlap."""
import csv,json,subprocess,time
from pathlib import Path
suffix=Path.cwd().name.split('.')[-1].lower();prefix='phaseb-'+suffix+'-'
assigned=set();end=time.time()+5400
with Path('pair-overlap.csv').open('w',buffering=1) as f:
    w=csv.writer(f);w.writerow(['unix_s','active_containers','GPU index/memory MiB/utilization percent'])
    while time.time()<end:
        names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
        active=sorted(n for n in names if n.startswith(prefix))
        for n in active:
            if n in assigned:continue
            cpus='24-47,72-95' if 'pair01-' in n else '0-23,48-71'
            if subprocess.run(['docker','update','--cpuset-cpus',cpus,n],capture_output=True).returncode==0:
                assigned.add(n)
                with Path('pair-cpu-assignment.jsonl').open('a') as a:print(json.dumps([time.time(),n,cpus]),file=a)
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
        w.writerow([round(time.time(),3),','.join(active),' | '.join(gpu)])
        if Path('restored-32777.json').exists() and not active:break
        time.sleep(3)
