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
    def flush_routes292(self,key):
        from collections import Counter
        seq=probe292.records.pop('route',[])
        probe292.save(f'routes-{key}-{self.rank}.json',seq)
        return dict(rank=self.rank,total=len(seq),cores=dict(Counter(x['kind'] for x in seq if x['op']=='core')),
                    reused=dict(Counter(x['kind'] for x in seq if x['reuse'])),
                    graph=dict(Counter(g[0]+'-'+str(g[1]) for x in seq for g in x['graphs'] if g[2])),
                    fallback=sum(not g[2] for x in seq for g in x['graphs']),
                    matched=sum(bool(x['matched']) for x in seq),fused=sum(x['fused'] for x in seq))

    def flush_queued292(self,tag):
        import hashlib,json
        seq=probe292.records.pop('queued',[])
        probe292.save(f'queued/{tag}-{self.rank}.json',seq)
        seen=[];mixed=0;shape=[]
        for q in seq:
            for r in q['rows']:
                if r[0] not in seen:seen.append(r[0])
            if len(set(r[3] for r in q['rows']))==2:mixed+=1
            shape.append((q['op'],q['depth'],q['width'],q['rows']))
        return dict(rank=self.rank,shape=hashlib.sha256(json.dumps(shape).encode()).hexdigest(),
                    steps=len(seq),first_seen=seen,mixed=mixed,calls=sum(x['inputs'] for x in seq),reuse=sum(x['reuse'] for x in seq))
