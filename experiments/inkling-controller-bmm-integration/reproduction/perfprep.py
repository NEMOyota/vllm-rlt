from pathlib import Path
import ast,shutil
r=Path.cwd()
old=r.parent/'bmm69655.b1miNX'
# Recreate the archived class-dispatched blend on a private subclass of the native core layer.
# Only the reference service receives this disposable plugin tree.
ref=r/'historical-control'
if not ref.exists():
 shutil.copytree(r/'combined',ref)
 c=ref/'vllm_rlt/models/inkling2/controller.py'
 mod=ast.parse((old/'loop.py').read_text())
 cls=next(v for v in mod.body if isinstance(v,ast.ClassDef) and v.name=='Inkling2LoopDecoderLayer')
 fn=next(v for v in cls.body if isinstance(v,ast.FunctionDef) and v.name=='blend')
 import textwrap
 with c.open('a') as f:
  f.write('\nfrom vllm.models.inkling2.nvidia.loop import sm12x_bf16_ll_gemm,use_sm12x_bf16_ll_gemm\nfrom bi69655 import bmm_batch_invariant as controller_down_bmm\nclass ArchivedBlendLayer(Inkling2LoopDecoderLayer):\n'+textwrap.indent(ast.unparse(fn),'    ')+'\n')
 s=c.read_text().replace('layer.blend = MethodType(_batch_invariant_blend, layer)','layer.__class__ = ArchivedBlendLayer')
 c.write_text(s)
 shutil.copy(old/'bi69655.py',ref/'bi69655.py')
p=r/'serving-perf.py'
s=(r/'serving.py').read_text().replace("budget,arm=root.name.split('-')","budget,arm,round_id=root.name.split('-')").replace('for rep in (-1,0,1,2):','for rep in (-1,int(round_id)):').replace("cases=[('fixed',1),('fixed',4),('mixed',8),('dynamic',16),('dynamic',32),('dynamic',64),('dynamic',128),('azure',8),('azure',16),('azure',32),('azure',64)]","cases=[('fixed',1),('mixed',8),('azure',32),('azure',64),('dynamic',64),('dynamic',128)]")
p.write_text(s)
s=(old/'serving.sh').read_text()
s=s.replace('for budget in fixed memory; do\n for arm in A0 B0 C0 B1 C1; do','''for rep in 0 1 2;do
 case "$rep" in 0) order="C0 CH C1";; 1) order="C1 C0 CH";; 2) order="CH C1 C0";; esac
 for budget in fixed memory; do
 for arm in $order;do''').replace('dir=$budget-$arm','dir=$budget-$arm-$rep; src=$r/combined; [[ $arm != CH ]] || src=$r/historical-control; bi=true; [[ $arm != C0 ]] || bi=false').replace('$r/src:/src:ro','$src:/src:ro').replace(' -v "$r/loop.py:/opt/inkling-venv/lib/python3.12/site-packages/vllm/models/inkling2/nvidia/loop.py:ro"','').replace(' -e RLT_EXPERIMENT_BMM69655="${arm:1}"','').replace('rlt_tp_decode_padding\'','rlt_tp_decode_padding\'').replace('{"rlt_tp_decode_padding":\'"$on"\'}','{"rlt_tp_decode_padding":\'"$on"\',"rlt_inkling_batch_invariant_bmm":\'"$bi"\'}').replace('python3 "$r/serving.py"', 'python3 "$r/serving-perf.py"')
s=s.replace('  id=$("${cmd[@]}")','  date +%s.%N >"$dir/start"; id=$("${cmd[@]}")').replace('  nvidia-smi','  date +%s.%N >"$dir/healthy"; nvidia-smi')
(r/'run-perf.sh').write_text(s+'\ndone\n')
