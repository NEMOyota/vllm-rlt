"""Use only nvidia-smi samples whose UTC timestamps fall in formal HTTP windows."""
import csv,json,datetime,sys,statistics,re
from pathlib import Path
from collect import read,save
def samples(d):
    with (d/'gpu.csv').open() as fp:
        lines=csv.reader(fp);next(lines)
        for row in lines:
            if len(row)!=8:continue
            tm,idx,u,*more=[x.strip() for x in row]
            t=datetime.datetime.strptime(tm,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
            nums=[float(x.split(' ')[0]) if re.match('^[0-9]',x) else None for x in more]
            yield int(t*1e9),int(idx),u,nums
def run(root,dest,names):
    dest.mkdir(exist_ok=True,parents=True)
    keys=['mem_MiB','util_pct','power_W','temp_C','SM_MHz']
    preps=[];rows=[];warn=[]
    for d in sorted(root.iterdir()):
        if names and d.name not in names:continue
        record=read(d/'contract.json',{})
        if record.get('test')!='formal' or not (d/'finished.json').exists():continue
        gpu=list(samples(d));all_=[]
        for f in sorted(d.glob('formal-*/*.json')):
            if f.stem.endswith('-drain'):continue
            w=read(f);stamp=(d.name,w['name'],w['stage'])
            lo,hi=w['begin_unix_ns'],w['end_unix_ns']
            sel=[s for s in gpu if lo<=s[0]<=hi]
            all_+=sel
            dr=read(f.with_name(f.stem+'-drain.json'))
            for x in dr['jit']:
                warn.append(dict(job=d.name,work=w['name'],stage=w['stage'],kernel=x.split('during inference: ')[-1].split(' ')[0],message=x))
            for idx in sorted({s[1] for s in sel}):
                lines=[s for s in sel if s[1]==idx]
                row=dict(job=d.name,work=w['name'],stage=w['stage'],gpu=idx,uuid=lines[0][2],samples=len(lines))
                for i,k in enumerate(keys):
                    vals=[v[3][i] for v in lines if v[3][i]!=None]
                    if vals:row[k]=statistics.mean(vals)
                rows.append(row)
        env=read(d/'environment.json')
        for i in sorted({s[1] for s in gpu}):
            ss=[s for s in all_ if s[1]==i]
            if not ss:continue
            row=dict(job=d.name,arm=record['arm'],gpu=i,uuid=ss[0][2],samples=len(ss))
            for j,k in enumerate(keys):
                vals=[v[3][j] for v in ss if v[3][j]!=None]
                if vals:row[k]=statistics.mean(vals);row['max_'+k]=max(vals)
            preps.append(row)
    save(dest/'gpu-formal.csv',preps);save(dest/'gpu-window-samples.csv',rows);save(dest/'runtime-jit.csv',warn)
    print(len(rows),'window-GPU samples,',len(preps),'session-GPU summaries,',len(warn),'JIT messages')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])

