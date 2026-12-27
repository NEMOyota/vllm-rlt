"""Out-of-band fork triage with matched prompts and the server's own pause(keep)."""
from pathlib import Path
import os,concurrent.futures as cf,time
from measure292 import one,read,put,wave,requests
def run(d,url,work,drain,note):
    spec=read(Path(os.environ.get('TARGETS_FILE',str(Path(__file__).with_name('targets-plan.json')))))
    (d/'logits').mkdir()
    targets={};batch=[];profiles=[]
    def add(z,kind,group,forced=False):
        tag=('fixed' if forced else 'fork')+str(len(batch))
        for target in group:
            job=work[target['k']]['jobs'][target['i']]
            targets[f"p292{tag}r{target['i']:03}"]=len(job['prompt'])+target['t']-1
        batch.append(dict(key=z['k'],tag=tag,kind=kind,group=group,forced=forced))
    for k in dict.fromkeys(x['k'] for x in spec['selected']):
        group=[z for z in spec['selected'] if z['k']==k]
        for z in group:
            for _ in range(2):add(z,'as_served',[z])
        for z in group:
            for kind in ('in_order','reversed','natural_alone','history_alone','history_2','history_5','history_8'):
                add(z,kind,[z],kind.startswith('history'))
    put(d/'target-plan.json',batch);put(d/'targets.json',targets)
    def staged(indexed,tag):
        requests.post(url+'/pause?mode=keep&clear_cache=false',timeout=40).raise_for_status()
        with cf.ThreadPoolExecutor(max_workers=len(indexed)) as pool:
            fut=[]
            try:
                for i,j in indexed:
                    fut.append(pool.submit(one,url,j,i,tag));time.sleep(.017)
                time.sleep(.08)
            finally:requests.post(url+'/resume',timeout=30).raise_for_status()
            return [f.result() for f in fut]
    for p in batch:
        tag,k,kind=p['tag'],p['key'],p['kind']
        w=work[k];jobs=w['jobs'];z=p['group'][0];i=z['i']
        n=min(w['concurrency'],8)
        if kind=='as_served':
            rows=wave(url,w,tag)
        elif kind=='natural_alone':rows=[one(url,jobs[i],i,tag)]
        elif p['forced']:
            first=dict(jobs[i],prompt=jobs[i]['prompt']+z['prefix'],max_tokens=1)
            width=int(kind.split('_')[-1]) if kind!='history_alone' else 1
            indexed=[(i,first)]+[(j+len(jobs),dict(first)) for j in range(1,width)]
            rows=staged(indexed,tag) if width>1 else [one(url,first,i,tag)]
        else:
            begin=(i//n)*n;inds=[j for j in range(begin,min(begin+n,len(jobs)))]
            if kind=='reversed':inds.reverse()
            rows=staged([(j,dict(jobs[j],max_tokens=max(jobs[j]['max_tokens'],z['t']+1))) for j in inds],tag)
        put(d/(tag+'.json'),rows);drain(d,None)
        failed=[(r['index'],r.get('error')) for r in rows if r.get('error')]
        if failed:raise RuntimeError(failed[:2])
        for goal in p['group']:
            r=next(x for x in rows if x['index']==goal['i'])
            t=0 if p['forced'] else goal['t']
            rec=dict(tag=tag,k=k,i=goal['i'],fork=goal['t'],kind=kind,history_ok=bool(p['forced'] or r['ids'][:t]==goal['prefix']),
                     token=r['ids'][t],vector=f"p292{tag}r{goal['i']:03}",prefix=goal['prefix'] if p['forced'] else r['ids'][:t])
            profiles.append(rec)
            note(tag,k,goal['i'],kind,'matched history',rec['history_ok'],'token',rec['token'])
    put(d/'screen.json',profiles)
    count=len(list((d/'logits').glob('*.npy')))
    note('captured logits',count,'targets',len(profiles))
    if count<len(profiles):raise RuntimeError('Insufficient logits')

