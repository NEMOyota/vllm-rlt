"""Build summaries from accepted four-rank runs. Never use unsuccessful controls."""
import csv,json,sys
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1]);base=p/'analysis'
def read(n):return json.loads((base/n).read_text())
def write(n,x):(base/n).write_text(json.dumps(x,indent=2)+'\n')
q=read('qualified-attempts.json')['accepted']; iso=read('isolation-detail.json')
checks={}
for n,rs in iso.items():
 if not rs:continue
 checks[n]=dict(arm=q[n]['arm'],ranks=len(rs),outside_permitted_write_bytes=[r['outside_real_writes'] for r in rs],tail_slot_patterns=[sorted(set(tuple(v['tail']) for v in r['owners'].values())) for r in rs])
write('padding-isolation-summary.json',dict(attempts=checks,scope='Physical bytes outside true writes across six Prelude layers after one graph. Sampling is a later stage.'))
ops='embedding norm.q norm.k norm.v proj.q proj.k proj.v proj.r proj.gate proj.sinks decode.q decode.rel.keys0_64 decode.gate decode.sinks attention.out o_proj.out conv2.reduced conv2.out mlp.in mlp.out conv3.reduced conv3.out layer0.residual layer0.next'.split()
rows=list(csv.DictReader((base/'pairwise.csv').open()))
first={}
for pair in sorted({r['pair'] for r in rows if r['probe']=='True'}):
 rs=[r for r in rows if r['pair']==pair and r['probe']=='True'];checked=sorted({r['op'] for r in rs})
 dif=[r for r in rs if r['equal']=='False']; op=next((k for k in ops if any(r['op']==k for r in dif)),None)
 first[pair]=dict(first_measured=op,observations=[r for r in dif if r['op']==op],checked=checked,missing=[k for k in ops if k not in checked],downstream=[k for k in ops if any(r['op']==k for r in dif)])
write('first_divergence.json',first)
env={'rlt':'8388958292cc0fad05e630ef9bfb8dc3550108a2','vllm':'6b013f57739fd3d7d3d009921b5391b27825cc49','checkpoint':'657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2','devices':(p/'hardware.csv').read_text(),'image':(p/'image-id.txt').read_text(),'topology':(p/'topology.txt').read_text()}
write('environment.json',env)
cfg={}
for n,rec in q.items():
 d=Path(rec['path']);ranks=json.loads((d/'ranks.json').read_text())
 cfg[n]=dict(arm=rec['arm'],operator_trace=rec['probe'],command=json.loads((d.parent/'argv.json').read_text()),rank_details=[{k:v for k,v in r.items() if k not in ('groups','pid')} for r in ranks],inputs=json.loads((d.parent/'inputs.json').read_text()),actual_rows=json.loads((d/'timeline-0.json').read_text())['timeline'][-1])
 # Emit the actual request prefixes from the pinned legacy-client prompt function.
 old=cfg[n].pop('inputs')
 actual=[]
 for j in range(8):
    ids=old['256'][j % 4];offset=(j//4)*13;length=1 if rec['arm']=='R2' and j>=5 else 8
    actual.append(dict(id=f'qualC8s{j}',prompt_ids=(ids[offset:]+ids[:offset])[:length],seed=2411+j,max_tokens=88,ignore_eos=True,allowed_token_ids=[42],temperature=0))
 cfg[n]['request_plan']=actual
write('experiment_config.json',cfg)
