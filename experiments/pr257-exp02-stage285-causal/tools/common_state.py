"""Import only the five targets' live historical KV / Short Conv bytes at the boundary."""
import re,json
from pathlib import Path
import torch

def install(rank,rows,model,md,xs):
    ref=torch.load(f'/frozen/entry-{rank}.pt',map_location='cpu',weights_only=False)
    def ids(sp):return [(re.search('qualC8s(\\d+)',r)[1],p,c,d,f) for r,p,c,d,f in sp[:5]]
    assert ids(rows)==ids(ref['rows']) and len(rows)>=5
    assert torch.equal(xs[0][0,:5].cpu(),ref['inputs'][0][0,:5])
    assert torch.equal(xs[3][:5].cpu(),ref['inputs'][3][:5])
    groups={n:g for g in json.loads(Path('/data/ranks.json').read_text())[rank]['groups'] for n in g['names']}
    owners={}
    for layer in model.layers:
        for p,owner in enumerate(layer.conv_states):
            n,kv=layer.attn._pass_cache(p);owners[n]=kv;owners[owner.prefix]=owner.kv_cache
    assert set(owners)==set(ref['owners'])
    protected=set();writes=[];source_pages=set();changed=0
    for name,t in owners.items():
        d=ref['owners'][name]; assert list(t.shape)==d['shape'] and str(t.dtype)==d['dtype']
        baseline=ref['caches'][d['storage']].view(t.dtype).as_strided(d['shape'],d['stride'],d['offset'])
        src=ref['meta'][name]['block_table']; dest=md[name].block_table.cpu()
        g=groups[name];block=g['block'];win=re.search(r'sliding_window=(\d+)',g['params'])
        addr=t.untyped_storage().data_ptr()
        for j,(_,pos,*_) in enumerate(rows):
            first=max(0,pos-int(win[1])+1) if win else 0
            ix=torch.arange(first,pos)
            pages=dest[j,ix//block].long();assert bool((pages>0).all())
            if j>=5:
                protected.update((addr,int(pg)) for pg in pages)
                protected.add((addr,int(md[name].slot_mapping[j])//block))
                continue
            sp=src[j,ix//block].long();assert bool((sp>0).all())
            source_pages.update((addr,int(pg)) for pg in pages)
            col=ix%block
            b=baseline[sp,:,col].contiguous()
            before=t[pages.to(t.device),:,col.to(t.device)].cpu()
            if not torch.equal(before.view(torch.uint8),b.view(torch.uint8)):
                changed+=1
                writes.append((t,pages,col,b))
    assert source_pages.isdisjoint(protected),'control/target share writable backing page'
    for t,p,c,b in writes:t[p.to(t.device),:,c.to(t.device)]=b.to(t.device)
    return dict(replaced_owner_rows=changed,protected_control_pages=len(protected),target_pages=len(source_pages))
