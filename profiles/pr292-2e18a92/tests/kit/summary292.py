"""Produce paired and unpaired controls. Always report both directions and noisy cases."""
import sys,json,csv,statistics as st,collections,itertools
from pathlib import Path
from collect import read,save
from metrics292 import compare
def csvrows(path):return list(csv.DictReader(path.open()))
def dump(p,v):p.write_text(json.dumps(v,indent=2))
def median(x):return st.median(x)
def make(src,dst,names,blocks,pairs,expected):
    dst.mkdir(exist_ok=True,parents=True)
    jobs=[x for d in blocks for x in d.values()]
    sessions=[x for x in csvrows(src/'sessions.csv') if x['job'] in jobs]
    win=[x for x in csvrows(src/'windows.csv') if x['job'] in jobs]
    ids=read(src/'ids.json')
    assert len(jobs)==len(sessions)==len(blocks)*len(names) and len(win)==len(jobs)*expected*3
    for group in blocks:
        ss=[x for x in sessions if x['job'] in group.values()]
        assert len(set(x['device_pair'] for x in ss))==1
        for x in ss:
            assert x['finished']=='True' and x['remaining'] in ('','[]','False') and x['drain']=='True',x['job']
            assert x['auto']==str(x['arm']!='A') and x['nblocks']=='3072'
            assert all(int(x['active_rows_'+str(i)])==0 and int(x['loop_states_'+str(i)])==0 for i in range(2)),x['job']
    inverse={v:(i+1,a) for i,set_ in enumerate(blocks) for a,v in set_.items()}
    total=lambda k:sum(int(x[k]) for x in win)
    objs=collections.defaultdict(list)
    for r in win:
        assert r['stage'].startswith('formal-') and r['test']=='formal'
        assert r['failed']=='0' and r['complete']==r['requests']
        outs=ids[r['job']][r['work']+'@'+r['stage']]
        assert r['hash']==outs['hash']
        assert len(outs['ids'])==int(r['requests']) and sum(map(len,outs['ids']))==int(r['output_tokens'])
        objs[r['job'],r['work']].append(r)
    assert len(objs)==len(jobs)*expected and all(len(v)==3 for v in objs.values())
    info=dict(windows=len(win),services=len(sessions),success=total('complete'),failed=total('failed'),tokens=total('output_tokens'),merged_requests=total('merged_requests'),
              finite_window_metrics=sum(x['missing_metrics']=='[]' for x in win),preemptions=sum(int(float(x['preempt'] or 0)) for x in sessions),
              jit_windows=sum(int(x['jit'])>0 for x in win),jit_work=collections.Counter(x['work'] for x in win if int(x['jit'])),
              corrupt=sum(int(float(x['nan'] or 0)) for x in sessions),zero_after_all=True,graph_entries=list(sorted(set(int(x['graphs']) for x in sessions))),
              peak_kv_sample=max(int(x['sampled_peak_kv'] or 0) for x in win))
    raw=compare(src,[(b[k],b[v]) for k,v in pairs for b in blocks],dst)
    ranges=csvrows(dst/'metric-ranges.csv')
    group=collections.defaultdict(list)
    for row in ranges:
        i,a=inverse[row['left']];j,b=inverse[row['right']]
        assert i==j
        key=(a,b,row['work'],row['metric'])
        group[key].append(row)
    out=[]
    for (a,b,k,m),rs in group.items():
        if len(rs)!=2:continue
        x,y=rs
        rec=dict(base=a,after=b,work=k,metric=m)
        for i,r in enumerate(rs,1):
            rec.update({f'{c}{i}':r[c] for c in ('before','after','pct','pair_min','pair_max','left_min','left_max','right_min','right_max','jit_pairs')})
            rec['range_overlap'+str(i)]=max(float(r['left_min']),float(r['right_min']))<=min(float(r['left_max']),float(r['right_max']))
        rec['deltas_same_direction']=float(x['pct'] or 0)*float(y['pct'] or 0)>0
        out.append(rec)
    save(dst/'directions.csv',out)
    # Classify a cross-version fork as stable only if each side repeats the same
    # complete sequence in all three repetitions on both service starts.
    diff=[]
    for a,b in pairs:
        for k in sorted({r['work'] for r in win}):
            def sequences(name):
                return [ids[block[name]][k+'@formal-'+str(r)]['ids'] for block in blocks for r in (1,2,3)]
            x,y=sequences(a),sequences(b)
            for i,(u,v) in enumerate(zip(zip(*x),zip(*y),strict=True)):
                allseq=u+v;count=lambda r:len({tuple(s) for s in r})
                if count(allseq)==1:continue
                index=next(n for n,z in enumerate(zip(*allseq)) if len(set(z))>1)
                diff.append(dict(base=a,after=b,work=k,request=i,first_index_0=index,base_tokens=[s[index] for s in u],new_tokens=[s[index] for s in v],
                     base_distinct=count(u),after_distinct=count(v),stable=count(u)==count(v)==1,
                     no_common_complete_output=not bool({tuple(t) for t in u}&{tuple(t) for t in v})))
    save(dst/'reproducibility.csv',diff)
    counts=[]
    for a,b in pairs:
        rows=[r for r in raw if inverse[r['left']][1]==a and inverse[r['right']][1]==b]
        forks=[x for x in diff if x['base']==a and x['after']==b]
        counts.append(dict(base=a,after=b,paired=sum(r['n'] for r in rows),different=sum(r['different'] for r in rows),
                 variable_inputs=len(forks),stable_forks=sum(x['stable'] for x in forks),disjoint=sum(x['no_common_complete_output'] for x in forks)))
    save(dst/'output-check.csv',counts);dump(dst/'verification.json',info);print(info)
    return out
def plan(source,dest,grid,win):
    if grid=='main':
        blocks=[{x:f'{l}-main-{x}' for x in 'ABCPMDKX'} for l in 'LR']
        pairs=['AB','AC','BC','CP','CM','CD','CK','CX','PK','MK','DK','KX','DX','AX']
        n=13
    elif grid=='h100':
        blocks=[{x:f'{x}{i}' for x in 'ABC'+win} for i in (1,2)]
        pairs=['AB','AC','BC','C'+win,'A'+win,'B'+win]
        n=12
    elif grid=='gap':
        blocks=[{x:f'gap-{x}{i}' for x in 'CJ'} for i in (1,2)];pairs=['CJ'];n=5
    else:
        blocks=[{x:f'{l}-{grid}-{x}' for x in 'C'+win} for l in 'LR']
        pairs=['C'+win];n=5
    return make(source,dest,list(blocks[0]),blocks,pairs,n)
if __name__=='__main__':plan(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
