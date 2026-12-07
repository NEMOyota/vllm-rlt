from pathlib import Path
import re
import json
import numpy as np
from unittest.mock import patch
from vllm.distributed import get_tp_group
class Worker:
    def native_capture(self,mode):
        if mode=='off':
            self._patch.stop()
            np.savez_compressed(Path(__import__('os').environ['QUAL_DATA'])/f'native-{self._label}-r{get_tp_group().rank_in_group}.npz',**self._values)
            (Path(__import__('os').environ['QUAL_DATA'])/f'native-{self._label}-geometry-r{get_tp_group().rank_in_group}.json').write_text(json.dumps(self._geometry))
            return len(self._values)
        self._values={};self._geometry=[];self._label=mode
        sam=self.model_runner.sampler;cls=type(sam);original=cls.__call__
        def sample(obj,logits,b,*args,**kw):
            if obj is sam:
                for i,req in enumerate(b.req_ids):
                    m=re.search(r'witness(\d+)s(\d+)(?:-|$)',req)
                    if m and int(m[2])<int(m[1]) and i<logits.shape[0]:
                        pos=int(b.num_computed_tokens_np[i])
                        if pos>=32:self._geometry.append([m[1],pos,b.num_reqs,b.num_tokens,b.num_reqs_after_padding,b.num_tokens_after_padding])
                        if pos>=32:self._values[f'{m[1]}-{pos}-coda-2'+(f'-row{m[2]}' if int(m[2]) else '')+':logits']=logits[i].detach().float().cpu().numpy().copy()
            return original(obj,logits,b,*args,**kw)
        self._patch=patch.object(cls,'__call__',sample);self._patch.start()
        return True
