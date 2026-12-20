"""Offline test of the 204 custom windows and 126 native CLI specs. No model outputs."""
import json, tempfile
from pathlib import Path
from unittest.mock import patch
import series as s
import audit
from collections import Counter
def fake(url,row,i,tag,gate):
    if gate is not None:gate.wait(timeout=15)
    k=row['max_tokens']
    t=s.time.monotonic_ns()
    return dict(request_id='test'+tag+'s'+str(i),ids=[3]*k,events=[[t+1000+j*1000,1] for j in range(k)],
                start=t,end=t+k*1000+1300,budget=k)
def main():
    plan=s.dry()
    wc=0; counts=Counter()
    with patch.object(s.m,'one',fake):
        for c in s.jobs():
            if c['profile']=='audit':
                counts['observers']+=len(c['names'])
                continue
            if c['community']:
                for name in s.community.CASES:
                    for r in range(3):
                        args=s.community.arguments(name,'http://127.0.0.1',c['model'],c['arm'],r,'/out')
                        assert args[args.index('--num-warmups')+1]=='8' and '--profile' not in args
                        wc+=1
            for r in (-1,0,1,2):
                for n in c['names']:
                    w=s.wave(n,r)
                    scaled={**w,'offsets_ns':[v//1000 for v in w.get('offsets_ns',[])]}
                    t=s.runwave('http://mock.invalid',scaled,'offline')
                    rec=s.stats(c,n,r,t)
                    assert rec['failed']==0 and rec['input_sha']==s.sha(w)
                    counts['warmup' if r<0 else 'custom']+=1
                    if r>=0:counts['custom_requests']+=rec['requests']
                    if n in s.FAIR:assert rec['short_eligible'] and rec['long_eligible']
    assert counts['custom']==204 and counts['warmup']==68 and wc==126 and counts['observers']==48
    print(json.dumps(dict(community_cli=wc,**counts,windows=plan['formal'],status='offline only')))
if __name__=='__main__':main()
