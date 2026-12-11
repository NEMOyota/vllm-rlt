from pathlib import Path
import shutil
d=Path("stage");d.mkdir(exist_ok=True)
shutil.copytree("tools",d/"tools",dirs_exist_ok=True)
for k in ("cache","kernel-cache"):
 if not (d/k).exists(): (d/k).symlink_to(Path(k).resolve())
shutil.copy("../bmm69655.b1miNX/tools/gpu_client.py",d/"tools/gpu_client.py")
p=d/"tools/ops_trace.py";s=p.read_text().split('from vllm.models.inkling2.nvidia import loop as loop_module')[0]
s+='''
from torch.utils._python_dispatch import TorchDispatchMode
from vllm_rlt.models.inkling2 import controller as prod
class DownAndUp(TorchDispatchMode):
    def __init__(self,prefix):
        super().__init__()
        self.prefix=prefix
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        y=func(*args,**(kwargs or {}))
        if func in (torch.ops.aten.bmm.default,torch.ops.aten.bmm.dtype):
            kind="down" if y.dtype==torch.bfloat16 else "gain"
            for j,t in enumerate(y):put(f"{self.prefix}.{kind}{j}",t)
        return y
def instrument(model):
    from types import MethodType
    original_down=prod.bmm_batch_invariant
    def down(x,w):
        y=original_down(x,w)
        prefix="attnblend" if x.shape[0]==3 else "mlpblend"
        for j,t in enumerate(y):put(f"{prefix}.down{j}",t)
        return y
    prod.bmm_batch_invariant=down
    for i in model.loop_core:
        l=model.layers[i];orig=l.blend
        def obs(self,streams,dest,msg,norm,eps,_fn=orig):
            prefix="attnblend" if msg.shape[0]==3 else "mlpblend"
            with DownAndUp(prefix):y=_fn(streams,dest,msg,norm,eps)
            for j,t in enumerate(y):put(f"{prefix}.out{j}",t)
            return y
        l.blend=MethodType(obs,l)
'''
p.write_text(s)
p=d/"tools/boundary.py";s=p.read_text().replace(' def qualification_config(self):',''' def init_worker_extension(self):
    super().init_worker_extension()
    runner=self.model_runner
    orig=runner.load_model
    def load(*args,**kwargs):
        result=orig(*args,**kwargs)
        m=runner.get_model().model
        self._original_bindings=[m.layers[i].blend.__module__ for i in m.loop_core]
        ops_trace.instrument(m)
        return result
    runner.load_model=load
 def qualification_config(self):''').replace('d["binding"]=[getattr(l.blend,"__module__",None) for i,l in enumerate(m.layers) if i in m.loop_core]','d["binding"]=self._original_bindings')
p.write_text(s)
