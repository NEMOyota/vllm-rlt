"""Check completeness without silently treating an absent witness as a pass."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from statistics import median
def load(p):return json.loads(Path(p).read_text())
db=load('GRAPH-COST-DATABASE.json')
qa=load('correctness-index.json'); st=load('states.json') if Path('states.json').exists() else {}; logits=load('native-logits.json') if Path('native-logits.json').exists() else {}
items=[]
def check(name,passed,actual):items.append({'check':name,'ok':bool(passed),'observed':actual})
res={r['arm']:r for r in db['resources']}
rounds=Counter((x['tp'],x['suite'],x['case'],x['concurrency'],x['mode'],x['round']) for x in db['serving_rounds'] if x['round']>=0)
for tp in (2,4):
    pre=f't{tp}'
    for suite in ('budget','fixed-all','same-kv'):
        modes='ABC' if suite=='same-kv' else 'ABCD'
        absent=[(m,c,case,i) for m in modes for c in (8,16,32,64,128) for case in (['mixed' if c==8 else 'dynamic']+(['azure'] if c<128 and suite!='same-kv' else [])) for i in range(3) if rounds[tp,suite,case,c,m,i]!=1]
        check(f'TP{tp}/{suite} 三次独立正式测量',not absent,{'missing_or_duplicate':absent})
    cap=[(res.get(pre+'fixed'+m,{}) or {}).get('kv_tokens') for m in ('sparse','dense','native')]
    check(f'TP{tp} 各独立固定 KV 实例的实测容量一致',all(cap) and len(set(cap))==1,cap)
    for m in ('sparse','sync'):
        r=qa.get(pre+m,{});v=r.get('physical',{});q=r.get('repeat',{});cancel=r.get('cancel',{})
        check(pre+m+'随机对照',v.get('seqs')==45 and v.get('equal_seq')==45 and q.get('equal_seq')==45 and r.get('seed_changes')==3,[q,v,r.get('seed_changes')])
        check(pre+m+'取消和下一批请求',cancel.get('equal')==3 and cancel.get('total')==3,cancel)
        fn=Path(pre+m)
        for loops in (2,3):
            scope=[]
            for ff in sorted(fn.glob(f'scope{loops}-rank*.json')):
                probe=load(ff)['rows'];dec=[k for _,__,typ,k,*t in probe if typ=='stage' and not any(s[4] for s in k[1])]
                scope.append([len(dec),sum(bool(k[2]) and k[2]>len(k[1]) for k in dec)])
            check(pre+m+f' 短循环/完整循环{loops}的派发',len(scope)==tp and all(n>0 and (p==0 if loops==2 else p>0) for n,p in scope),scope)
    active=qa.get(pre+'sparse',{}).get('replacement',{})
    check(pre+' 同时取消与补充',active.get('equal')==3 and active.get('new_completed')==3,active)
    pressure=qa.get(pre+'pressure-repeat',qa.get(pre+'pressure',{}))
    for sch in ('sync','pressure'):
        rng=(pressure if sch=='pressure' else qa.get(pre+sch,{})).get('rng_state',{})
        check(pre+sch+' RNG seed/position 与物理参考逐行一致',rng.get('row_histories',0)>=3 and rng['expected']==rng['equal']==rng['row_histories'] and not any(x['bad'] for x in rng['geometry'].values()),rng)
    for t in (0,.85):
        prs=[v for v in qa.get(pre+'forced',{}).get('forced_preemption',[]) if v['temp']==t and v['mode']=='C']
        check(pre+f' 强制抢占并完整重算（temperature {t}）',len(prs)==1 and prs[0]['equal']==3 and len(prs[0]['victims'])>=3,prs)
    z=pressure.get('soak',{});o=pressure.get('pressure_reuse',{})
    check(pre+' 持续 KV 压力与资源回收',z.get('sample_duration_s',0)>=599 and z.get('peak_kv',0)>=.9 and bool(z.get('completed')) and z['completed'][0]['metrics']['running']==z['completed'][0]['metrics']['waiting']==0,z)
    check(pre+' 页与 slot 分配给不同请求',o.get('reassigned_pages',0)>0 and o.get('reassigned_slots',0)>0,o)
    labels=[x for x in db['rank_checks'] if x['arm'].startswith(pre)]
    check(pre+' 所有已采集 rank 路径相同',bool(labels) and all(v['identical'] for v in labels),{'count':len(labels),'divergences':[v['label'] for v in labels if not v['identical']]})
    trans=Path(pre+'sparse/transitions-r0.json')
    if trans.exists():
        r=load(trans); p=[x['path'] for x in r if not x['prefill']]
        ok=('eager' in p and 'graph' in p[:p.index('eager')] and 'graph' in p[p.index('eager')+1:])
        check(pre+' graph→eager→graph',ok,dict(Counter(p)))
    ref=[v for k,v in st.items() if k.startswith(pre)]
    check(pre+' 逐值状态与未用页 canary',len(ref)==tp and all(sum(x['n'] for x in v['Physical']['categories'].values())>0 and all(x['n']==x['same'] for x in v['Physical']['categories'].values()) and not any(v['isolation'][k] for k in ('changed','bad','errors')) and v['isolation']['canaries']>0 for v in ref),{'rank_count':len(ref)})
    dist=logits.get(str(tp),{}).get('logits',{}).get('Padded vs DPadded',[])
    check(pre+' native logits 可比较',len(dist)==12,{'n':len(dist),'exact':sum(v['exact'] for v in dist),'top1_equal':sum(v['top1_equal'] for v in dist)})
    observed=defaultdict(set)
    for v in db['stage_measurements']:
        if v['tp']==tp and v['at_target'] and v['collective_ms'] is not None:
            observed[v['prompt_context'],v['target_live'],v['requested_bucket']].add((v['rank'],v['op'],v['depth']))
    missing=[]
    for ctx in (16,192):
        for w,bs in {3:[0,3,4],5:[0,5,8],7:[0,7,8],9:[0,9,12,16],17:[0,17,24,32],33:[0,33,48,64]}.items():
            for b in bs:
                if len(observed[ctx,w,b])!=5*tp:missing.append([ctx,w,b,len(observed[ctx,w,b])])
    check(pre+' 所有目标桶具有匹配实际宽度的各深度通信计时',not missing,{'missing':missing})
if Path('matched-history-index.json').exists():
    histories=load('matched-history-index.json')
    for tp in (2,4):
        for t in (0,85):
            matching=[x for x in histories if x['tp']==tp and x['left']==f'{t}-matched-resume' and x['right']==f'{t}-physical-resume']
            x=matching[0] if matching else {}
            check(f'TP{tp} 抢占后匹配物理布局及自然历史，temperature={t/100}',len(matching)==1 and x['prefill_geometry_same'] and x['seed_matches']==x['chosen_matches']==x['total']==288 and x['logits']['equal']==x['logits']['count']==39 and x['states']['equal']==x['states']['count']==181,dict(real_sampler_rows=x.get('total'),logit_vectors=x.get('logits',{}).get('equal'),state_slices=x.get('states',{}).get('equal')))
m=qa.get('t4cancel-control',{}).get('matched_cancel',{})
for case in ('free','fixed'):
    x=m.get(case,{})
    check('TP4 相同边界下取消并替换，'+case,x.get('same_geometry') and x.get('survivors_equal')==x.get('survivors')==3 and x.get('new_equal'),x)
for p in (32769,32777):
    file=Path(f'restored-{p}.json'); ids=load(file)['choices'][0].get('token_ids',[]) if file.exists() and file.stat().st_size else []
    check(f'原服务 {p} 恢复推理',len(ids)==4,ids)
Path('acceptance.json').write_text(json.dumps(items,ensure_ascii=False,indent=1))
print(f'{sum(v["ok"] for v in items)}/{len(items)} checks passed')
for v in items:
    if not v['ok']:print('REVIEW',v['check'],str(v['observed'])[:155])
