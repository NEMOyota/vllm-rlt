import json
from pathlib import Path
from unittest.mock import patch
from vllm.distributed import get_tp_group
from native_probe import Worker
exec(compile((Path(__file__).with_name('native-geometry.py')).read_text(), 'native-geometry.py', 'exec'))
class Native(Worker):
    def native_diag(self,label):
        import torch
        rank=get_tp_group().rank_in_group
        if label=='off':
            self.prof_hook.stop()
            if self.prof is not None and not self.prof_done:
                self.prof.stop();self.prof.export_chrome_trace(f'/data/native-kernels-{self.prof_label}-r{rank}.json')
            return self.prof_count
        self.prof=None;self.prof_count=0;self.prof_done=False;self.prof_label=label
        runner=self.model_runner;old=runner.execute_model
        def run(*args,**kwargs):
            self.prof_count+=1
            if self.prof_count==3:
                self.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                self.prof.start()
            try:return old(*args,**kwargs)
            finally:
                if self.prof_count==7 and self.prof is not None:
                    self.prof.stop();self.prof.export_chrome_trace(f'/data/native-kernels-{label}-r{rank}.json');self.prof_done=True
        self.prof_hook=patch.object(runner,'execute_model',run);self.prof_hook.start()
        return True
    def audit(self,label):
        rank=get_tp_group().rank_in_group
        if label=='info':
            g=self.model_runner.cudagraph_manager
            return [rank,'native',{'FULL':len(g.graphs),'plans':{k.name:len(v) for k,v in g._capture_descs.items()}}]
        if label=='off':
            self.hook.stop()
            (Path('/data')/f'{self.label}-r{rank}.json').write_text(json.dumps(self.rows))
            return len(self.rows)
        self.label=label;self.rows=[]
        runner=self.model_runner
        fn=runner.prepare_inputs
        def record(plan,state,desc,*a,**kw):
            out=fn(plan,state,desc,*a,**kw)
            self.rows.append(dict(op='model',live=out.num_reqs,physical=out.num_tokens_after_padding,req=out.req_ids,depth=-1,variant=str(desc.cg_mode),path=desc.cg_mode.name,prefill=state.has_prefill,pos=[]))
            return out
        self.hook=patch.object(runner,'prepare_inputs',record);self.hook.start();return rank
