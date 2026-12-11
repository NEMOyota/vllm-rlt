from pathlib import Path
p=Path('replay.py');s=p.read_text().replace('from bi69655 import bmm_batch_invariant','from vllm_rlt.ops.batch_invariant_bmm import bmm_batch_invariant');p.write_text(s)
p=Path('shapes-v2.py');p.write_text(p.read_text().replace('range(1, 129)', 'list(range(1, 129)) + [129,256,512]').replace('range(1,129)','list(range(1,129)) + [129,256,512]').replace('128, 9216','512, 9216').replace('128,9216','512,9216'))
p=Path('tools/gpu_case.py');s=p.read_text();a=s.index('        "-v", f"{root}/loop.py:');b=s.index('        args.image,',a);s=s[:a]+s[b:];s=s.replace('    if args.kind == "tp1":\n        serv[', '''    import os as _os
    if _os.getenv("RUN_BI")=="1":
        if "--additional-config" in serv:
            i=serv.index("--additional-config")+1;cfg=json.loads(serv[i])
            cfg["rlt_inkling_batch_invariant_bmm"]=True;serv[i]=json.dumps(cfg)
        else:serv += ["--additional-config",'{"rlt_inkling_batch_invariant_bmm":true}']
    if args.kind == "tp1":
        serv[''');s=s.replace('src = root / ("base" if args.arm == "U" else "src")','src = Path(os.environ["BI_SRC"])').replace('"candidate": "8388958292cc0fad05e630ef9bfb8dc3550108a2"','"candidate": os.environ["BI_SRC"]');p.write_text(s)
p=Path('tools/experiments/h100-tp2-qualification/history/pad_state.py');s=p.read_text().replace('try:record(variant,step,xs,kw,out)','try:record(variant,step,xs,kw,out[0] if isinstance(out,tuple) and len(out)==2 and isinstance(out[1],bool) else out)');p.write_text(s)
p=Path('tools/boundary.py');s=p.read_text();i=s.index(' def arm_boundary(');s=s[:i]+''' def qualification_config(self):
    d=super().qualification_config()
    m=self.model_runner.get_model().model
    d["binding"]=[getattr(l.blend,"__module__",None) for i,l in enumerate(m.layers) if i in m.loop_core]
    return d
'''+s[i:];p.write_text(s)
p=Path('tools/gpu_case.py');s=p.read_text().replace('        if sorted(r["rank"]', '''        expected="vllm_rlt.models.inkling2.controller" if os.environ.get("RUN_BI")=="1" else "vllm.models.inkling2.nvidia.loop"
        assert all(r["binding"]==[expected]*12 for r in ranks),ranks
        if sorted(r["rank"]''');p.write_text(s)
p=Path('model.sh');s=p.read_text().split('export TRACE_LAYER=1')[0];p.write_text(s+'''
set -e
bash micro-integration.sh >micro.log 2>&1
export TRACE_LAYER=0
for variant in standalone combined;do
 export BI_SRC="$root/$variant"
 for flag in 0 1;do
  export RUN_BI=$flag
  for arm in $(if test "$variant" = standalone; then echo B; else echo 'B C'; fi);do
   mode=(); if test "$variant" = standalone && test "$flag" = 1; then mode=(--eager); fi
   run natural "$arm" --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8 "${mode[@]}"
   if test "${#mode[@]}" != 0; then run natural "$arm" --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8;fi
  done
 done
done
''')
