"""Match live boundaries only under equal rank, row IDs, history and physical shape."""
import csv,json,sys
from pathlib import Path
from collections import Counter
from collect import save
def read(f):return json.loads(f.read_bytes())
def extract(a,b,d):
    res=[];bad=[];unmatched=[]
    for f in sorted(a.glob('routes-*-0.json')):
        name=f.name[7:-7]
        ta,tb=(read(t/'diag'/(name+'.json')) for t in (a,b))
        assert ta['work_sha']==tb['work_sha']
        same=[r['ids']==s['ids'] for r,s in zip(ta['raw'],tb['raw'],strict=True)]
        def identity(q):
            return json.dumps([q['op'],q['depth'],q['geom'],q['width']],separators=(',',':'))
        for rank in (0,1):
            rr=[read(t/f'routes-{name}-{rank}.json') for t in (a,b)]
            x,y=[{identity(q):q for q in run if 'geom' in q and 'states' in q} for run in rr]
            row=dict(work=name,rank=rank,requests=len(same),different=same.count(False),
                     steps_A=len(x),steps_B=len(y),matched=0,mixed=0,explicit=0,binds=0,preps_A=0,preps_B=0,
                     positions=0,hidden=0,attn=0,conv=0,active_slots=0,logits=0,padded=0,diff=0,nonfinite=0,empty=0)
            def compare(key,kind,l,r):
                row[kind]+=1
                if not l[2] or not r[2]:row['nonfinite']+=1
                if l!=r:
                    bad.append(dict(work=name,rank=rank,where=key,field=kind,left=l,right=r))
                    row['diff']+=1
            for k in sorted(set(x)|set(y)):
                if k not in x or k not in y:
                    unmatched.append(dict(work=name,rank=rank,geometry=k,missing='A' if k not in x else 'B'))
                    continue
                u,v=x[k],y[k]
                if not all(same[int(g[0])] for g in v['geom']):continue
                row['matched']+=1;row['mixed']+=v['kind']=='mixed'
                row['binds']+=v['reuse'];row['explicit']+=v['explicit']
                row['preps_A']+=len(u['prepared']);row['preps_B']+=len(v['prepared'])
                row['padded']+=v['t']<v['width']
                for field in ('positions','hidden'):
                    if field in u and field in v:compare(k,field,u[field],v[field])
                assert set(u['states'])==set(v['states'])
                for layer,left in u['states'].items():
                    right=v['states'][layer]
                    if left['mask']!=right['mask']:
                        bad.append(dict(work=name,rank=rank,where=k,field=layer+'/mask',left=left['mask'],right=right['mask']))
                        row['diff']+=1;continue
                    row['active_slots']+=sum(left['mask'])
                    if not any(left['mask']):
                        row['empty']+=1;continue
                    compare(k+'-'+layer,layer.split('/')[-1],left['value'],right['value'])
            def sig(q):
                return json.dumps([q['logit_ids'],q['pos'],q['tokens'],q.get('width')])
            p,q=[{sig(v):v['logit_hashes'] for v in run if 'logit_hashes' in v} for run in rr]
            if all(same):
                for k in sorted(p.keys()&q.keys()):
                    for i,(m,n) in enumerate(zip(p[k],q[k],strict=True)):
                        compare(k+'-'+str(i),'logits',m,n)
            res.append(row)
    d.mkdir(parents=True,exist_ok=True)
    save(d/'state-coverage.csv',res)
    save(d/'state-differences.csv',bad)
    save(d/'state-nonmatching-layouts.csv',unmatched)
    print('mismatched fields',len(bad),'unpaired layouts',len(unmatched))
    print({k:sum(q[k] for q in res) for k in res[0] if k not in ['rank','work','requests','different']})
    print('different outputs',sum(q['different'] for q in res if q['rank']==0))
if __name__=='__main__':extract(*map(Path,sys.argv[1:]))

