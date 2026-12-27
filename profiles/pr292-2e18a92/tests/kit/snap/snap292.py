"""Read-only worker methods. The runner calls them only outside timed requests."""
import os,sys
from collections import Counter
from pathlib import Path

class Snapshot:
    def out_of_window292(self,action):
        import torch, vllm, vllm_rlt
        from vllm_rlt.core.loop_types import LoopLayout
        r=self.model_runner
        device=r.device
        torch.cuda.synchronize(device)
        m=r._loop_cudagraph_manager
        proc=Path('/proc/self/status').read_text()
        def mem():
            return dict(allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device),
                        peak_allocated=torch.cuda.max_memory_allocated(device),peak_reserved=torch.cuda.max_memory_reserved(device))
        info=dict(rank=int(self.rank),pid=os.getpid(),device=str(device),mem=mem(),
                  cpus=sorted(os.sched_getaffinity(0)),mem_policy=Path('/proc/self/numa_maps').read_text().splitlines()[0].split()[1],
                  mem_nodes=[x.split()[-1] for x in proc.splitlines() if x.startswith('Mems_allowed_list')],cache_blocks=r.kv_cache_config.num_blocks,
                  graphs=len(m.entries) if m else 0,active_rows=len(r.req_states.req_id_to_index),
                  scheduler=r.scheduler_config.scheduler_cls.__str__() if isinstance(r.scheduler_config.scheduler_cls,str) else str(r.scheduler_config.scheduler_cls),
                  executor=str(r.parallel_config.distributed_executor_backend),
                  diagnostic_loaded='probe292' in sys.modules,source=str(vllm_rlt.__file__),
                  vllm=vllm.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,
                  loop_states=len(r._loop_states),draft_states=len(r._draft_states))
        if action=='reset':
            torch.cuda.reset_peak_memory_stats(device)
            info['after_reset']=mem()
        if action=='startup':
            weights=Counter(); exceptional=[];kv=[];examples=[]
            model=r.get_model()
            for name,p in model.named_parameters():
                if not p.numel(): continue
                weights[str(p.dtype)]+=p.numel()
                row=[name,str(p.dtype),list(p.shape),str(p.device)]
                if p.dtype!=torch.bfloat16:exceptional.append(row)
                elif len(examples)<10:examples.append(row)
            buffers=Counter()
            buf_names=[]
            for name,buf in model.named_buffers():
                buffers[str(buf.dtype)]+=buf.numel()
                if buf.numel()>100000:buf_names.append([name,str(buf.dtype),list(buf.shape)])
            methods=Counter();quant_samples=[]
            for name,layer in model.named_modules():
                mth=getattr(layer,'quant_method',None)
                if mth is not None:
                    cls=type(mth).__name__
                    methods[cls]+=1
                    if methods[cls]<=2:
                        quant_samples.append(dict(module=name,method=cls,
                            params=[[k,str(v.dtype),list(v.shape)] for k,v in layer.named_parameters(recurse=False)],
                            buffers=[[k,str(v.dtype),list(v.shape)] for k,v in layer.named_buffers(recurse=False)]))
            info.update(weights_mode=str(getattr(r.model_config,'quantization',None)),
              buffers=dict(buffers),large_buffers=buf_names,actual_methods=dict(methods),quant_samples=quant_samples)
            for j,lyr in enumerate(model.model.layers):
                for depth,conv in enumerate(lyr.conv_states):
                    for kind,(label,v) in [('attn',lyr.attn._pass_cache(depth)),('conv',(conv.prefix,conv.kv_cache))]:
                        kv.append(dict(kind=kind,layer=j,depth=depth,name=label,shape=list(v.shape),
                            dtype=str(v.dtype),device=str(v.device),stride=list(v.stride()),size=v.numel()))
            layout=LoopLayout.from_model_config(r.model_config)
            graphs=[]
            for key,entry in m.entries.items():
                mode=key[0].name
                wrap=entry.forward
                if mode=='FULL':
                    handles=[id(x.cudagraph) for x in wrap.concrete_cudagraph_entries.values() if x.cudagraph is not None]
                else:
                    handles=[id(x.capture) for x in wrap.entries.values() if x.capture is not None]
                graphs.append([mode,repr(key[1]),key[2],handles])
            info.update(model_bytes=r.model_memory_usage,param_numel=dict(weights),sample_params=examples,nonbf16=exceptional,
                        cache=kv,kv_groups=[dict(names=list(g.kv_cache_specs),block=g.block_size,page=g.page_size_bytes,
                            manager=g.manager_cls.__name__) for g in r.kv_cache_config.kv_cache_groups],
                        layout=dict(passes=layout.num_loops,variable=layout.variable_depth,shared=r.model_config.hf_text_config.loop_share_cache),
                        async_sched=r.scheduler_config.async_scheduling,joined=r._loop_input_builder.tp_graph_padding,
                        full=list(m.full_decode_sizes),piece=list(m.piecewise_sizes),graph_handles=graphs,
                        fail_on_nan=os.environ.get('VLLM_RAISE_ON_LOGIT_NANS'),nan_check=getattr(r.sampler,'compute_nans',None),
                        matmul_precision=torch.get_float32_matmul_precision(),bf16_reduced=str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                        tf32=str(torch.backends.cuda.matmul.allow_tf32),cuda_arch=list(torch.cuda.get_device_capability(device)),
                        uuid=str(getattr(torch.cuda.get_device_properties(device),'uuid','unknown')))
        return info
