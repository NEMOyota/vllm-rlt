"""Reject incomplete or mislabeled profiles. No inferred steps or split events."""
import collections
import gzip
import json
import math
import sys
import time
from pathlib import Path


def verify(path):
    info=json.loads((path/'context.json').read_bytes())
    seq=json.loads((path/'clock.json').read_bytes())['events']
    count=5*(math.ceil(info['prompt']/info['chunk'])+info['cap']-1)
    by={}
    for kind in ['schedule','mp_submit','consume','commit']:
        by[kind]=[r for r in seq if r[0]==kind]
    assert len(by['commit'])==info['cap'], len(by['commit'])
    steps=[x[4]['step'] for x in by['schedule']]
    assert len(steps)==count,(count,len(steps))
    for k in ('mp_submit','consume'):
        assert [x[4]['step'] for x in by[k]]==steps, (k,len(by[k]))
    assert all(x[4]['async_rpc'] for x in by['mp_submit'])
    assert [s[0] for s in steps]==['prelude','core','core','core','coda']*(count//5)
    first=next(i for i,z in enumerate(steps) if not z[4])
    assert steps[first][1]==info['prompt']
    assert by['schedule'][first+1][4]['committed']==1
    assert by['schedule'][first+1][4]['pending']==0
    first_p=by['schedule'][first][4]
    print('FIRST',info['arm'],first,first_p,flush=True)
    summaries=[]
    for file in sorted(path.glob('*.pt.trace.json.gz')):
        t=time.monotonic()
        with gzip.open(file,'rb') as stream: trace=json.load(stream)
        ev=trace['traceEvents']
        categories=collections.Counter(x.get('cat','') for x in ev)
        marks=sorted([x for x in ev if x.get('cat')=='user_annotation' and x['name'].startswith('pr4/')],key=lambda x:x['ts'])
        ops=[x for x in ev if x.get('cat')=='cpu_op']
        summary=dict(file=file.name,events=len(ev),size=file.stat().st_size,
                     shapes=sum(bool(x.get('args',{}).get('Input Dims')) for x in ops),
                     stacks=categories['python_function'],
                     memory=sum(x.get('name')=='[memory]' for x in ev),
                     markers=len(marks),cpu=len(ops),kernels=categories['kernel'],
                     replay=sum(x.get('name')=='cudaGraphLaunch' for x in ev),
                     parse_s=round(time.monotonic()-t,3))
        print('CHECK',summary,flush=True)
        assert summary['markers']==count and summary['cpu'] and summary['kernels'] and summary['replay']
        assert all(bool(summary[k])==(info['mode']=='full') for k in ('shapes','memory','stacks'))
        ranks=set()
        for mark,z in zip(marks,steps):
            _,rank,op,pos,n,depth,pref,ts=mark['name'].split('/')
            ranks.add(int(rank))
            assert [op,int(pos),int(n),int(depth),bool(int(pref))]==z[:5]
            assert abs((trace['baseTimeNanoseconds']-int(ts))/1000+mark['ts'])<50000
        assert len(ranks)==1
        summary.update(rank=ranks.pop())
        summaries.append(summary)
        del ev,trace,marks,ops
    assert sorted(x['rank'] for x in summaries)==[0,1]
    return dict(steps=count,first_decode=first,first_state=first_p,ranks=summaries)


if __name__=='__main__':
    p=Path(sys.argv[1])
    result=verify(p)
    (p/'passed.json').write_text(json.dumps(result,indent=1))
