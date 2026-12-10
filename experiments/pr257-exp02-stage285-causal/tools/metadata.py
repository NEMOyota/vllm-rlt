import sys,json,re
from pathlib import Path
import torch
root=Path(sys.argv[1]);summary={}
for run,rec in json.loads((root/'analysis/qualified-attempts.json').read_text())['accepted'].items():
 if not rec['probe']:continue
 d=Path(rec['path'])
 summary[rec['arm']]={}
 for i in range(4):
    v=torch.load(d/f'entry-{i}.pt',map_location='cpu',mmap=True,weights_only=False)
    m=v['meta']['model.layers.0.attn']
    def small(t):
        if torch.is_tensor(t):return t.tolist() if t.numel()<=256 else dict(shape=list(t.shape))
        return t
    target=set();controls=set()
    groups={n:g for g in json.loads((d/'ranks.json').read_text())[i]['groups'] for n in g['names']}
    for owner,l in v['owners'].items():
        meta=v['meta'][owner];block=l['shape'][2];table=meta['block_table'];slots=meta['slot_mapping']
        assert l['offset'] % l['stride'][0]==0 and l['stride'][0]*2==65536, (owner,l)
        window=re.search(r'sliding_window=(\d+)',groups[owner]['params'])
        for j,(_,pos,*_) in enumerate(v['rows']):
            ix=torch.arange(max(0,pos-int(window[1])+1) if window else 0,pos)
            ids=table[j,ix//block].tolist()+[int(slots[j])//block]
            dest=target if j<5 else controls
            dest.update((l['storage'],l['offset']//l['stride'][0]+int(pg)) for pg in ids)
    residual_alias=target&controls
    assert not residual_alias
    pars={k:small(a) for k,a in m.items() if torch.is_tensor(a) or isinstance(a,(int,bool,str,float))}
    owners=v['owners'];batch=v['batch'] or {}
    summary[rec['arm']][i]=dict(target_pages_including_current=len(target),control_pages_including_current=len(controls),target_control_page_overlap=len(residual_alias),seq_and_dispatch=pars,mask=small(v['padding']),batch={k:small(t) for k,t in batch.items()},folded_weights=json.loads((d/f'weights-{i}.json').read_text()),preempt_events=len((d/'natural-preempt.jsonl').read_text().splitlines()) if (d/'natural-preempt.jsonl').exists() else 0,stack_input_blocks=v['stack_input_blocks'])
(root/'analysis/physical-metadata.json').write_text(json.dumps(summary,indent=2))
