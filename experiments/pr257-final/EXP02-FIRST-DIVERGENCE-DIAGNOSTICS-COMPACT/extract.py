import ast, collections, hashlib, io, json, re, shutil, zipfile
from pathlib import Path

def read(p): return json.loads(p.read_text())
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
windows={'tp4-sync-168':(280,295),'tp2-sync-100':(30,45),'tp4-sync-100':(120,180)}
paths=read(Path('src/paths.json')); base=Path('diagnostics'); base.mkdir()
tensor=[];alignment=[];summary={}; source={}; cats={'hidden','stack','logits','kv','conv','inputs','bank'}
def category(s):return 'conv' if '.conv' in s else 'kv' if s.endswith('.kv') else s
for case,arms in paths.items():
 tp=int(case[2]);mode=case.split('-')[1];blocks=case.split('-')[2]
 ev=Path('src')/('EXP02-tp4-sync-supplement.json' if case=='tp4-sync-100' else f'EXP02-tp{tp}-natural.json')
 obs=read(ev)[mode+'-'+blocks]; assert obs['inputs']==arms
 first=Path('src')/('EXP02-tp4-sync100-first.json' if case=='tp4-sync-100' else f'EXP02-tp{tp}-{mode}-first.json')
 summary[case]=dict(pair=obs,first_by_rank=read(first) if first.exists() else None)
 for arm,data in zip('BC',arms):
  data=Path(data); run=data.parent; root=run.parents[2]; dest=base/case/arm;dest.mkdir(parents=True)
  hashes=root/'release.h8E3ep/evidence/EXP02'/run.parent.name/run.name/'raw-SHA256SUMS'
  checks=dict((rel,h) for h,rel in (l.split(' ',1) for l in hashes.read_text().splitlines()))
  source[str(dest.relative_to(base))]=dict(attempt=str(run),index=str(hashes),files={})
  files=source[str(dest.relative_to(base))]['files']
  for rel,h in checks.items():
   if not (rel.startswith('data/') or rel in ('argv.json','engine.log','inputs.json','client-status.json','wave.py','client-b.py','workloads.py','legacy-client.py') or rel in ('tools/state_wave.py','tools/gpu_client.py','tools/pad_state.py','tools/first_recovery.py')):continue
   target=dest/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(run/rel,target);assert sha(target)==h,rel;files[rel]=h
  plan=read(data/'natural-plan.jsonl'); old=read(run/'inputs.json')
  func=next(n for n in ast.parse((run/'legacy-client.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prompt')
  ns={'old':old};exec(compile(ast.Module(body=[func],type_ignores=[]),'archived_prompt','exec'),ns)
  write(dest/'derived-input-token-ids.json',[ns['prompt'](j,plan['prompt']) for j in range(plan['live'])])
  if case not in windows:continue
  lo,hi=windows[case]
  for rank in range(tp):
   raw=read(data/f'padRecovery-rank{rank}.json')['rows'];stages=[];idx=collections.defaultdict(list)
   for trace_i,r in enumerate(raw):
    if r[2]!='stage' or not r[3][1]:continue
    op,spans,pad,variant,path=r[3]; n=len(stages)
    rec=dict(stage=n,trace_row=trace_i,op=op,physical=pad or sum(s[2] for s in spans),variant=variant,path=path,spans=spans,rows=[])
    stages.append(rec)
    for row,(rid,pos,length,depth,prefill) in enumerate(spans):
     m=re.search(r'qualC(\d+)s(\d+)(?:-|$)',rid);assert m
     width,member=map(int,m.groups());key=f'{width}-{pos}-{op}-{depth}'+(f'-row{member}' if member else '')
     if not prefill and member<width:idx[key].append((n,row,rid,pos))
     rec['rows'].append(dict(request=rid,position=pos,physical_row=row,present=set()))
   f=data/f'padRecovery-states-r{rank}.npz'; slim=dest/f'window-r{rank}.npz'
   with zipfile.ZipFile(f) as z,zipfile.ZipFile(slim,'w',compression=zipfile.ZIP_DEFLATED) as out:
    for nm in z.namelist():
     key,field=nm[:-4].split(':',1);matches=idx.get(key,[])
     if len(matches)!=1:continue
     stage,row,rid,pos=matches[0]
     if not lo<=stage<=hi:continue
     b=z.read(nm);stream=io.BytesIO(b);assert stream.read(6)==b'\x93NUMPY'
     version=stream.read(2)[0];size=int.from_bytes(stream.read(2 if version==1 else 4),'little'); hdr=ast.literal_eval(stream.read(size).decode().strip())
     out.writestr(nm,b);tensor.append([case,arm,rank,stage,row,rid,pos,nm[:-4],hdr['descr'],hdr['shape'],str(slim.relative_to(base))])
     stages[stage]['rows'][row]['present'].add(category(field))
   for rec in stages[lo:hi+1]:
    for row in rec['rows']:
     found=row.pop('present');row['missing_categories']=sorted(cats-found);row['available_categories']=sorted(found)
    alignment.append(dict(case=case,arm=arm,rank=rank,**rec))
write(base/'tensor-index.json',dict(columns=['case','arm','rank','stage','physical_row','request_id','token_position','key','npy_dtype','shape','npz'],records=tensor))
write(base/'stage-alignment.json',alignment);write(base/'first-difference-summary.json',summary)
write(base/'MANIFEST.json',dict(source=source,windows=windows,stage_convention='Zero-based nonempty stage events in original row order, fixed-history padRecovery. Free generation is a separate wave. Row suffix denotes request member, not physical row. Only uniquely located keys included. Missing categories include unobserved or non-unique mappings. NPY payload copied verbatim; original hook materialized tensors in FP32. Input tokens reconstructed with archived prompt function and inputs.json.',cases=list(paths)))
print('mapped',len(tensor),'stages',len(alignment),flush=True)
