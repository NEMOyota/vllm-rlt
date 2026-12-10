"""Fail closed on the specific conclusions in the accompanying stage-285 report."""
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1])
def get(n):return json.loads((p/n).read_text())
rep=get('repeatability_report.json');pre=get('prestate_manifest.json');q=get('qualified-attempts.json')['accepted']
for role in ('R1','R2','R3'):
    assert len(set(rep[role]['unprobed']))>=3 and len(rep[role]['probed'])>=1
    assert all(rep[role]['post_equal_to_first'].values())
    for run in rep[role]['unprobed']+rep[role]['probed']:
        assert set(pre[run])==set('0123')
        for v in pre[run].values():
            assert len(v['sha256'])==98 and not v['prestate_mismatches_vs_first'] and not v['fallback']
rows=list(csv.DictReader((p/'operator_comparison.csv').open()))
for pair in ['R1-R2','R1-R3','R2-R3']:
    for rank in range(4):
        rs=[r for r in rows if r['pair']==pair and r['rank']==str(rank) and r['probe']=='True']
        assert len(rs)==36*5
        for r in rs:
            assert not any(int(r[n]) for n in ('nan_B','nan_C','inf_B','inf_C'))
        counts=[int(r['neq']) for r in rs if r['op']=='conv2.reduced']
        assert counts==([0]*5 if pair=='R2-R3' else [0,133,288,405,541])
        if pair=='R2-R3':assert all(r['equal']=='True' for r in rs)
        assert all(r['equal']=='True' for r in rs if r['op']=='o_proj.out')
for arm,l in get('historical-post-validation.json').items():
    assert len(l)==100 and all(r['equal'] for r in l)
m=get('physical-metadata.json')
for rank in '0123':
    assert m['R1'][rank]['folded_weights']==m['R2'][rank]['folded_weights']==m['R3'][rank]['folded_weights']
    for r in m.values():assert r[rank]['preempt_events']==0
    assert m['R3'][rank]['batch']['idx_mapping']==list(range(5))
    assert m['R3'][rank]['mask']==[False]*5+[True]*3
for n,case in get('padding_isolation_report.json')['attempts'].items():
    assert case['ranks']==4 and all(not any(c.values()) for c in case['outside_permitted_write_bytes'])
    if case['arm']=='R3':assert all(x==[[-1,-1,-1]] for x in case['tail_slot_patterns'])
for dir in (p/'collectives').iterdir():
    for rank in range(4):
        d=json.loads((dir/f'collective-{rank}.json').read_text())
        for mode,r in d['summary'].items():
            assert r['width_difference']['different']==(3243 if 'one-channel' in dir.name else 1367)
            assert r['tail_change']['different']==0 and r['stable']
        if 'one-channel' not in dir.name:assert all(r['vs_engine']['different']==0 for r in d['observations'])
old=get('upstream-baseline.json')
assert {r.get('arm') for r in old.values() if r.get('status')=='COMPLETE'}=={'R1','R2'}
for run in old.values():
    if run['status']=='COMPLETE':assert all(all(r['taps_equal'].values()) and all(r['persist_equal'].values()) for r in run['ranks'])
print('PASS — four-rank state, all three comparisons, repeated service boots, operator replays, upstream and padding storage checks')
