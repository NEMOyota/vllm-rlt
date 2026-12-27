"""Verify 512 prefill + 1 decode on both ranks using pre-existing audit files.

Usage: python check_513.py /path/to/PR292-TP2-review /path/to/output
The archived graph audit used a 640-token step budget and a 512-token chunk limit.
"""
import csv,tarfile,json,sys,hashlib
from pathlib import Path
from collections import Counter
def compare(base,dst):
    dst.mkdir(exist_ok=True,parents=True)
    table=[];coverage=[]
    with tarfile.open(base/"h100/trajectory/audit-rows.tgz") as archive:
        for arm in 'ACX':
            for name in ('m1-512','m1-513','m1-2048'):
                byrank=[json.load(archive.extractfile(f"out/audit-{arm}/routes-{name}-{rank}.json")) for rank in (0,1)]
                n=0
                for i,(r,s) in enumerate(zip(*byrank,strict=True)):
                    if r['kind']!='mixed' or r['op']!='core' or r['t']!=513:continue
                    for k in ('op','depth','t','width','kind','reuse','mode','graphs','geom','matched','tokens','pos'):
                        assert r[k]==s[k],(arm,name,i,k)
                    assert r['graphs']==[['PIECEWISE',520,True]]
                    assert sorted((row[2],row[3]) for row in r['geom'])==[(1,0),(512,1)]
                    prev=byrank[0][i-1]
                    assert (prev['op'],prev['depth']) in [('prelude',0),('core',0),('core',1)]
                    same=all(seq[i-1].get('geom')==seq[i]['geom'] and seq[i-1]['width']==seq[i]['width'] for seq in byrank)
                    expect=arm=='X' and same
                    assert r['reuse']==expect
                    for seq in byrank:
                        assert [p[0] for p in seq[i]['prepared']]==([] if expect else ['prepare_inputs','prepare_attn'])
                        if expect:
                            assert seq[i]['matched'] and seq[i]['positions']==seq[i-1]['positions']
                    n+=1
                    table.append(dict(arm=arm,source=name,group=i,core=r["depth"],tokens=r["t"],width=r["width"],
                                      hits=int(expect),same_input_as_previous=int(same),prev_op=prev['op'],
                                      previous_kind=prev['kind'],previous_width=prev['width'],
                                      switched_from_explicit=int(prev['op']=='prelude' and prev['explicit'] and expect),
                                      two_rank_groups_checked=1,query_rows=json.dumps(r['geom'])))
                assert n
    with tarfile.open(base/'h100/cohort.tgz') as t:
        for arm in 'ABCX':
            for trial in json.load(t.extractfile(f'out/{arm}/completed.json')):
                if trial['warm']:continue
                key=trial['tag']
                rows=[json.load(t.extractfile(f"out/{arm}/queued/{key}-{i}.json"))for i in (0,1)]
                assert rows[0]==rows[1]
                seq=rows[0];counts=Counter()
                for ix,r in enumerate(seq):
                    if r['op']!='core':continue
                    n=sum(q[3] for q in r['rows'])
                    typ='decode' if n==0 else 'prefill' if n==len(r['rows']) else 'mixed'
                    stable=r['rows']==seq[ix-1]['rows'] and r['width']==seq[ix-1]['width']
                    counts[typ]+=1
                    counts[typ+'_reused']+=int(r['reuse'])
                    counts[typ+'_stable']+=int(stable)
                    counts[typ+'_rebuild_after_change']+=int(not stable and not r['reuse'])
                    counts[typ+'_reuse_after_change']+=int(not stable and r['reuse'])
                for typ in ['decode','prefill','mixed']:
                    coverage.append(dict(arm=arm,mode=trial['mode'],trial=key,kind=typ,core=counts[typ],reused=counts[typ+'_reused'],
                                         same_rows_and_width=counts[typ+'_stable'],rebuild_after_change=counts[typ+'_rebuild_after_change'],
                                         reuse_after_change=counts[typ+'_reuse_after_change']))
    for filename,data in [('width-513.csv',table),('c128-coverage.csv',coverage)]:
        with (dst/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader();w.writerows(data)
    for arm in 'ACX':
        for name in ('m1-512','m1-513','m1-2048','all'):
            sub=[r for r in table if r['arm']==arm and name in ('all',r['source'])]
            print(arm,name,len(sub),[sum(s[k]for s in sub)for k in ('same_input_as_previous','hits','switched_from_explicit')])
    for arm in 'CX':
        for mode in ('small','index','large','free'):
            for kind in ('decode','prefill','mixed'):
                sub=[r for r in coverage if r['arm']==arm and r['mode']==mode and r['kind']==kind]
                print(arm,mode,kind,*[sum(s[k]for s in sub)for k in ('core','reused','same_rows_and_width','rebuild_after_change','reuse_after_change')])
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))

