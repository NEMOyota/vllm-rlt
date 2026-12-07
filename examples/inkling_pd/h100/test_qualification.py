import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from native_events import install_worker
from qualification import audit_lifecycle,execute,freeze,jobs
from qualification_cases import entries,read,verify_pages
from nixl_case import recorded_layout


class Agent:
    def make_prepped_xfer(self,*a,**kw): return 41
    def transfer(self,h): return "PROC"
    def check_xfer_state(self,h): return self.state
    def get_xfer_telemetry(self,h):
        return SimpleNamespace(totalBytes=96,descCount=2,xferDuration=19,postDuration=3)
    def release_xfer_handle(self,h): pass


class Worker:
    def __init__(self):
        self.nixl_wrapper=Agent()
    def _get_new_notifs(self): return set()
    def _compute_desc_ids(self,ids): return ids
    def _read_blocks(self,request_id,remote_request_id):
        a=self.nixl_wrapper
        h=a.make_prepped_xfer("READ",10,self._compute_desc_ids([7,8]),11,[5,6])
        a.transfer(h)
        return h


class Tests(unittest.TestCase):
    def test_native_probe_and_remapped_physical_bytes(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as hooks:
            root=Path(d)
            hooks.enter_context(patch.dict(os.environ,dict(RLT_QUAL_OUTPUT=d,RLT_PD_ROLE="decode",
                RLT_QUAL_CANCEL_TEST="1",RLT_PD_ROOT=d)))
            (root/"arm-cancel").touch()
            worker=Worker()
            install_worker(hooks,worker,True)
            a=worker.nixl_wrapper
            h=worker._read_blocks("dest","source")
            self.assertTrue((root/"native-proc").exists())
            (root/"client-closed").touch()
            a.state="PROC"; a.check_xfer_state(h)
            a.state="DONE"; a.check_xfer_state(h)
            a.get_xfer_telemetry(h); a.release_xfer_handle(h)
            self.assertTrue(any(r["event"]=="proc_after_close" for r in entries(root)))
            src={f"0/0/{i}":dict(id=5+i,bytes=48,sha=str(i)) for i in range(2)}
            dst={k:dict(v,id=v["id"]+2) for k,v in src.items()}
            verify_pages(root,src,dst,"dest")
            dst["0/0/0"]["id"]=99
            with self.assertRaisesRegex(AssertionError,"native descriptor"): verify_pages(root,src,dst,"dest")
            dst["0/0/0"]["sha"]="corrupt"
            with self.assertRaisesRegex(AssertionError,"whole page"): verify_pages(root,src,dst,"dest")

    def test_release_before_done_and_wrong_generation(self):
        def ev(event,t,**fields):
            return dict(event=event,ns=t,role="decode",rid="D",**fields)
        rows=[ev("request",0,ticket="ticket"),ev("acquire",1,blocks={"2":3}),
              ev("submit",2,transfer="T"),ev("state",3,transfer="T",state="DONE"),
              ev("finished_recving",4),ev("retire",4,blocks={"2":3}),ev("released",5)]
        audit_lifecycle(rows)
        rows[-1]["ns"]=2
        with self.assertRaisesRegex(AssertionError,"terminal"): audit_lifecycle(rows)
        rows[-1]["ns"]=5; rows[-2]["blocks"]={"2":4}
        with self.assertRaisesRegex(AssertionError,"lease"): audit_lifecycle(rows)

    def test_gate_dependencies_resume_and_evidence_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            args=SimpleNamespace(gate="gate5",profile="Core",out=out,mock=True,dry_run=False,
                                 requests=2,port=19912,diag_bytes=2<<30,fixed_bytes=8<<30)
            with self.assertRaises(FileNotFoundError): execute(args)
            args.gate="gate3"; execute(args)
            original=read(out/"gate3.json")
            execute(args); self.assertEqual(original,read(out/"gate3.json"))
            k=next(iter(original))
            (Path(original[k]["folder"])/"mock.json").write_text("{}")
            execute(args)
            self.assertNotEqual(original[k]["folder"],read(out/"gate3.json")[k]["folder"])
            args.gate="gate4"; execute(args)
            args.gate="gate5"; execute(args)
            self.assertEqual(len(read(out/"gate5.json")),126)
            self.assertEqual(read(out/"gate5-budget.json")["remaining"],0)
            args.requests+=1
            with self.assertRaisesRegex(ValueError,"changed"): execute(args)

    def test_worker_read_barrier_and_operator_capture(self):
        import torch
        from probe_worker import run_group
        ns=SimpleNamespace
        rid="dest"
        names=[f"layer.{i}.conv_state" for i in range(48)]
        ranges=[(0,1),(1,1),(2,1),(3,1)]
        cache={n:torch.zeros(3,1,512,8,dtype=torch.bfloat16) for n in names}
        for view in cache.values(): view[...,4:]=7
        class Layer:
            def conv_mix(self):
                return cache[names[0]][1,:,510,2].clone()
        layer=Layer()
        runner=ns(kv_caches_by_layer=cache,get_model=lambda:ns(model=ns(layers=[ns(attn_sconv=layer)])),
                  vllm_config=ns(scheduler_config=ns(max_num_seqs=1),compilation_config=ns(
                      static_forward_context={n:ns(stream_ranges=ranges) for n in names})),
                  kv_cache_config=ns(transfer_groups=[ns(layer_names=names,sliding_window_reach=3,block_size=512)]))
        step=ns(op=ns(name="PRELUDE"),spans=[ns(request_id=rid,token_start=513,token_end=514,depth=0)])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,dict(RLT_PD_ROOT=tmp,RLT_QUAL_OUTPUT=tmp,RLT_PD_ROLE="decode")):
            root=Path(tmp)
            (root/"admitted-lease.json").write_text(json.dumps(dict(rid=rid,blocks={"1":[3,1],"2":[4,1]})))
            def run(arm,done=True):
                return run_group(runner,step,None,(),{},lambda *a:layer.conv_mix(),dict(request=rid,done=done),
                                 [[1,2]],arm,root)
            with self.assertRaisesRegex(RuntimeError,"completed isolated"): run("pattern",False)
            for arm,want in [("original",0),("zero",0),("pattern",0),("effective_control",4)]:
                self.assertEqual(run(arm).item(),want)
                self.assertTrue(all(torch.all(v[...,4:]==7) for v in cache.values()))
            (root/"admitted-lease.json").write_text(json.dumps(dict(rid=rid,blocks={"1":[3,2],"2":[4,1]})))
            with self.assertRaisesRegex(RuntimeError,"exclusivity"): run("zero")
            self.assertTrue(list((root/"operator-bits").glob("*.bin")))

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("safetensors"),"needs safetensors")
    def test_semantic_gate_validates_captures_and_negative_control(self):
        import numpy as np
        import torch
        from safetensors.torch import save_file
        from qualification_cases import verify_probe,ARMS,Unobserved,sha
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for arm in ARMS:
                p=Path(tmp)/arm
                for d in ["dst/operator-bits","src"]: (p/d).mkdir(parents=True)
                def put(name,data): (p/name).write_text(json.dumps(data))
                put("case.json",dict(arm=arm))
                put("dst/blocks-0.json",dict(blocks=[[1,2]]))
                vals={f"conv_state{i}":torch.zeros(1,1,8,dtype=torch.bfloat16) for i in range(96)}
                put("src/owners-0.json",{n:dict(ranges=[(0,1),(1,1),(2,1),(3,1)]) for n in vals})
                save_file(vals,p/"src/pages.0.safetensors")
                put("comparison.json",[dict(ref_p_effective=0,p_d_full=0)]*101)
                put("canary-0.json",dict(done=True,before={"bytes":1},after={"bytes":1}))
                put("tokens.json",dict(free=[2,3]))
                blob=p/"dst/operator-bits/value"
                blob.write_bytes(bytes([arm=="effective_control"]))
                checksum=sha(blob); blob.rename(blob.with_name(checksum+".bin"))
                ev=[dict(op=op,depth=0,outputs=[["mix",checksum]],states=list(vals),changed=int(arm!="original"))
                    for op in ("PRELUDE","CORE","CODA")]
                (p/"dst/operators.jsonl").write_text("\n".join(map(json.dumps,ev)))
                for i in range(512,517):
                    np.save(p/("src" if i==512 else "dst")/f"logits-0-{i}.npy",np.arange(8))
                paths.append(p)
            verify_probe(paths)
            np.save(paths[1]/"dst/logits-0-514.npy",np.zeros(8))
            with self.assertRaisesRegex(AssertionError,"logits"): verify_probe(paths)
            np.save(paths[1]/"dst/logits-0-514.npy",np.arange(8))
            ref=(paths[0]/"dst/operators.jsonl").read_text()
            (paths[-1]/"dst/operators.jsonl").write_text(ref)
            import shutil
            shutil.copytree(paths[0]/"dst/operator-bits",paths[-1]/"dst/operator-bits",dirs_exist_ok=True)
            with self.assertRaises(Unobserved): verify_probe(paths)

    def test_matrix_and_real_layout_replay(self):
        core=jobs("gate5","Core")
        self.assertEqual(sum(r["budget"]=="equal_memory" and r["shape"] in ("short","decode","prefill")
                             for r in core),81)
        self.assertEqual(len(jobs("gate5","Full")),384)
        wire=jobs("nixl","NIXL-diagnostic")
        self.assertEqual(len(wire),20)
        self.assertTrue(all(r["layout"]=="recorded" for r in wire[-4:]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"map.json"
            entries=[dict(region=i%8,group=i%12,offset=(i//8)*32,bytes=8) for i in range(24)]
            path.write_text(json.dumps(dict(source=entries,destination=entries[::-1])))
            _,src=recorded_layout(path,0,192,24)
            _,dst=recorded_layout(path,1,192,24)
            self.assertEqual(src,dst[::-1])
            with self.assertRaises(ValueError): recorded_layout(path,1,191,24)
