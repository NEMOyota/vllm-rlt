"""Recompute time to tokens 1/2/4/8 and E2E from original HTTP arrivals.

Usage: python progression.py /path/to/PR292-TP2-review /path/to/out
No external dependencies, no GPU, no extraction. Fixed queue times exclude artificial hold.
No token is assigned a timestamp from a merged event. TTFT/E2E include all requests.
"""
from pathlib import Path
import csv,statistics,tarfile,json,math,sys,collections
def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def save(p,data):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def q(a,f):
    v=sorted(a)
    i=(len(v)-1)*f
    j=int(i)
    return v[j]+(v[math.ceil(i)]-v[j])*(i-j)
def consume(t,entry):
    return json.load(t.extractfile(entry))
def load(root):
    raw={}
    with tarfile.open(root/'h100/http-h100.tgz') as t:
        for row in t:
            if not row.isfile() or not row.name.endswith('/Dynamic-C128.json'):continue
            r=consume(t,row)
            job=row.name.split('/')[1]
            raw['HTTP-'+job[1],job[0],r['stage']]=dict(raw=r['raw'],metrics=r['http'],origin=None,seq=None)
    assert len(raw)==24
    with tarfile.open(root/'h100/cohort.tgz') as t:
        for arm in 'ABCX':
            for obs in consume(t,'out/'+arm+'/completed.json'):
                if obs['warm']:continue
                mode,tag=obs['mode'],obs['tag']
                r=consume(t,'out/'+arm+'/'+tag+'.json')
                origin=r['release'] if mode!='free' else None
                raw[mode,arm,tag]=dict(raw=r['raw'],metrics=obs['stats'],origin=origin,seq=obs['ranks'][0]['shape'])
    assert len(raw)==72
    return raw
def decode(trial):
    result={}
    for d in trial['raw']:
        t=d['start'] if trial['origin'] is None else trial['origin']
        e=d['events']
        assert d['done'] and d['http']==200 and not d.get('error')
        assert sum(r[1] for r in e)==len(d['ids'])==d['budget']>=8
        r=dict(first=(e[0][0]-t)*1e-6, e2e=(d['end']-t)*1e-6)
        if all(c==1 for _,c in e):
            r.update(second=(e[1][0]-t)*1e-6, fourth=(e[3][0]-t)*1e-6, eighth=(e[7][0]-t)*1e-6,
                     first_gap=(e[1][0]-e[0][0])*1e-6, to_eighth=(e[7][0]-e[0][0])*1e-6)
        result[d['index']]=r
    assert sorted(result)==list(range(128))
    return result
def compare(root,dst):
    dst.mkdir(parents=True,exist_ok=True)
    metrics='first second fourth eighth e2e first_gap to_eighth'.split()
    raw=load(root)
    summaries=[];paired=[];directions=[]
    trials={};groups=collections.defaultdict(list)
    for (mode,arm,label),session in sorted(raw.items()):
        points=decode(session)
        trials[mode,arm,label]=points
        qresult={}
        for k in metrics:
            data=[v[k] for v in points.values() if k in v]
            for pct in (50,95):
                qresult[f'{k}_p{pct}']=q(data,pct/100)
            if k in ('first','e2e','first_gap'):
                m='ttft' if k=='first' else k
                for pct in (50,95):assert abs(qresult[f'{k}_p{pct}']-session['metrics'][f'{m}_p{pct}_ms'])<1e-8
        summaries.append(dict(mode=mode,arm=arm,trial=label,all_n=len(points),unmerged_n=sum('eighth' in v for v in points.values()),**qresult))
        groups[mode,arm].append(qresult)
    for mode in sorted({mode for mode,_,_ in trials}):
        for pair in ('AC','BC','CX','AX'):
            a,b=pair
            assert len(groups[mode,a])==len(groups[mode,b])==3
            for k in groups[mode,a][0]:
                before=[r[k]for r in groups[mode,a]]
                after=[r[k]for r in groups[mode,b]]
                v0,v1=map(statistics.median,(before,after))
                directions.append(dict(mode=mode,pair=pair,metric=k,before_ms=v0,after_ms=v1,pct=(v1/v0-1)*100,diff_ms=v1-v0,
                                       improved_rounds=sum(y<x for x,y in zip(before,after))))
            for m,v,l in trials:
                if m!=mode or v!=a:continue
                left,right=trials[mode,a,l],trials[mode,b,l]
                geom=None if mode.startswith('HTTP') else raw[mode,a,l]['seq']==raw[mode,b,l]['seq']
                stats=collections.Counter()
                for i in left:
                    if 'eighth' not in left[i] or 'eighth' not in right[i]:continue
                    f=right[i]['first']-left[i]['first']
                    e=right[i]['eighth']-left[i]['eighth']
                    stats[(f<0,e<0)]+=1
                    paired.append(dict(mode=mode,pair=pair,trial=l,request=i,same_geometry=geom,ttft_diff_ms=f,tt8_diff_ms=e,
                                       ttft_to_tt8_diff_ms=e-f,e2e_diff_ms=right[i]['e2e']-left[i]['e2e']))
    save(dst/'per-window.csv',summaries)
    save(dst/'medians.csv',directions)
    save(dst/'paired.csv',paired)
    for pair in ('AC','BC','CX'):
        for mode in ('HTTP-1','HTTP-2','small','index','large','free'):
            s={r['metric']:r for r in directions if r['mode']==mode and r['pair']==pair}
            match=[p for p in paired if p['mode']==mode and p['pair']==pair]
            faster=[p for p in match if p["ttft_diff_ms"]<0]
            both=[p for p in faster if p["tt8_diff_ms"]<0]
            print(f"{pair}  {mode:6s}",' '.join(f"{s[k]['pct']:+5.1f}" for k in ('first_p50','second_p50','fourth_p50','eighth_p50','e2e_p50','eighth_p95','e2e_p95','to_eighth_p95')),len(both),len(faster),len(match))
if __name__=='__main__': compare(*map(Path,sys.argv[1:]))

