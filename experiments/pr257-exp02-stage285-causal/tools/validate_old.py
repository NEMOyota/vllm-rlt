from pathlib import Path
import json,sys,torch
torch.set_num_threads(1)
root=Path(sys.argv[1]);summary={}
for d in root.glob('upstream-*/runs/*/*/data'):
 files=sorted(d.glob('post-*.pt'))
 if len(files)!=4:
    summary[d.parent.name]=dict(status='INCOMPLETE',errors=[p.read_text()[:2000] for p in d.glob('error-*.txt')]);continue
 matched=[]
 for rank,p in enumerate(files):
    v=torch.load(p,map_location='cpu',weights_only=False); seq=json.loads((d/f'timeline-{rank}.json').read_text());role='R1' if seq['timeline'][-1][-1]==5 else 'R2';assert len(seq['timeline'][-1][1])==seq['timeline'][-1][-1]
    assert not v['fallback'] and not seq['required']
    refdata=next(Path(z['path']) for z in json.loads((root/'analysis/qualified-attempts.json').read_text())['accepted'].values() if z['arm']==role and z['probe'])
    ref=torch.load(refdata/f'post-{rank}.pt',map_location='cpu',weights_only=False)
    assert set(v['taps'])==set(ref['taps']) and set(v['post'])==set(ref['post'])
    matched.append(dict(rank=rank,physical_width=seq['timeline'][-1][-1],logical_rows=seq['timeline'][-1][1],taps_equal={k:torch.equal(t[:5].contiguous().view(torch.uint8),ref['taps'][k][:5].contiguous().view(torch.uint8)) for k,t in v['taps'].items()},persist_equal={k:torch.equal(t[:5].contiguous().view(torch.uint8),ref['post'][k][:5].contiguous().view(torch.uint8)) for k,t in v['post'].items()}))
 summary[d.parent.name]=dict(status='COMPLETE',arm=role,ranks=matched)
(root/'analysis/upstream-baseline.json').write_text(json.dumps(summary,indent=2))
