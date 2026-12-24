from snap292 import Snapshot
import probe292
probe292.register()

class DiagnosticSnapshot(Snapshot):
    def flush292(self,tag):
        if tag=='count':
            import torch
            packed={}
            for path,layer in self.model_runner.get_model().named_modules():
                impl=getattr(layer,'humming',None)
                if getattr(impl,'tensors',None):
                    packed[path]=dict(cls=type(impl).__name__,nvfp4=getattr(layer,'nvfp4',None),
                       states={name:{k:[str(t.dtype),list(t.shape),str(t.device)] for k,t in ts.items() if isinstance(t,torch.Tensor)}
                               for name,ts in impl.tensors.items()})
            probe292.save(f'humming-{self.rank}.json',packed)
        seq=probe292.records.pop(tag,[])
        if seq:probe292.save(f'worker-{tag}-{self.rank}.json',seq)
        return [self.rank,len(seq)]
