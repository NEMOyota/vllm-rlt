"""Exercise the actual diagnostic worker hooks on CPU tensors."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from round5_native import analyze, inspect_wave, make_plan
from round5_native_probe import Round5NativeObserver


class NativeTests(unittest.TestCase):
    def test_scheduler_replays_budget_and_records_actual_allocation(self):
        class Base:
            def __init__(self):
                self.max_num_scheduled_tokens = 512
                self.requests = []

            def add_request(self, req):
                self.requests.append(req.request_id)

            def schedule(self):
                self.used = self.max_num_scheduled_tokens
                return NS(num_scheduled_tokens=dict(zip(self.requests, [2, 3], strict=True)))

        spec = importlib.util.spec_from_file_location(
            "isolated_round5_sched", Path(__file__).with_name("round5_schedule.py")
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": NS(Scheduler=Base)}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NATIVE_BATCH_OUT=tmp):
            root = Path(tmp)
            (root / "waves.json").write_text(
                json.dumps({"rep": dict(rows=[1, 4], replay_from="cap")})
            )
            (root / "cap-allocations.json").write_text("[[[1,2],[4,3]]]")
            sched = module.NativeReplayScheduler()
            sched.add_request(NS(request_id="nb-rep-r4end"))
            self.assertEqual(sched.requests, [])
            sched.add_request(NS(request_id="nb-rep-r1end"))
            sched.schedule()
            self.assertEqual(sched.used, 5)
            self.assertEqual(sched.max_num_scheduled_tokens, 512)
            entry = json.loads((root / "schedule.jsonl").read_bytes())
            self.assertEqual(entry["allocations"], entry["planned"])

    def test_rebuild_full_attempt_for_requests_one_and_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            def save(name, data):
                (out / name).write_text(json.dumps(data))

            def append(name, data):
                with (out / name).open("a") as stream:
                    print(json.dumps(data), file=stream)

            prompts = [[i] * 128 for i in range(5)]
            plans = {
                f"case{s}": dict(rows=[1, 4], lengths={"1": 17, "4": 6}, probe=s != "off")
                for s in ("off", "cap", "rep1", "rep2", "rep3")
            }
            save("waves.json", plans)
            save("round5-prompts.json", prompts)
            save(
                "geometry-model.json",
                dict(
                    core=[1, 2],
                    layers=3,
                    passes=3,
                    vocab_size=5,
                    cache_groups=[dict(block_size=256, writes=True, sliding_window=0)],
                ),
            )
            visits = [
                dict(layer=i, pass_index=p) for i, p in [(0, 0), (1, 0), (1, 1), (1, 2), (2, 0)]
            ]
            for wave, plan in plans.items():
                save(
                    wave + ".json",
                    [dict(row=r, tokens=[r] * plan["lengths"][str(r)]) for r in (1, 4)],
                )
                for e in ("arrive", "enqueue"):
                    for r in plan["rows"]:
                        append("admission.jsonl", dict(wave=wave, event=e, row=r))
                if not plan["probe"]:
                    continue
                for t in range(17):
                    rows = [4, 1] if t < 6 else [1]
                    length = 1 if t else 128
                    n = len(rows) * length
                    offsets = [i * length for i in range(len(rows) + 1)]
                    gather = [x - 1 for x in offsets[1:]]
                    pos = 127 + t
                    positions = list(range(pos - length + 1, pos + 1)) * len(rows)
                    token_ids = [r for r in rows for _ in range(length)]
                    samples = []
                    for i, r in enumerate(rows):
                        if (r, t) in ((4, 5), (1, 16)):
                            file = f"{wave}-{r}.npy"
                            np.save(out / file, np.eye(5, dtype=np.float32)[r])
                            samples.append(
                                dict(
                                    request=r,
                                    position=pos,
                                    request_row=i,
                                    logits_row=i,
                                    token_row=gather[i],
                                    file=file,
                                    chosen=r,
                                )
                            )
                    table = f"table-{n}.npz"
                    table = f"{wave}-{t}-tables.npz"
                    writes = np.array(
                        [
                            [
                                (row + 1) * 256 + v
                                for i, row in enumerate(rows)
                                for v in positions[offsets[i] : offsets[i + 1]]
                            ]
                        ]
                    )
                    np.savez(
                        out / table, writes=writes, group0=np.array([[row + 1] for row in rows])
                    )
                    append(
                        "worker.jsonl",
                        dict(
                            wave=wave,
                            order=rows,
                            offsets=offsets,
                            actual=n,
                            padded=n,
                            slots=rows,
                            tokens=token_ids,
                            positions=positions,
                            ids=[f"nb-{wave}-r{r}end" for r in rows],
                            seq_lens=[pos + 1] * len(rows),
                            gather=gather,
                            attention={"owners": {"owner": 0}, "plans": [{}]},
                            visits=visits,
                            layouts={
                                k: dict(
                                    shape=[n if k in ("input_ids", "positions") else len(rows)],
                                    stride=[1],
                                    offset=0,
                                    dtype="torch.int64",
                                )
                                for k in ("input_ids", "positions", "seq_lens", "logits_indices")
                            },
                            tables=table,
                            samples=samples,
                        ),
                    )
                    append(
                        "schedule.jsonl", dict(wave=wave, allocations=[[r, length] for r in rows])
                    )
            result = analyze(out)
            self.assertEqual(result["status"], "NATIVE_INPUTS_REPEAT")
            self.assertEqual(result["targets"]["casecap"]["4"]["prefix"], [4] * 5)
            self.assertEqual(result["targets"]["casecap"]["1"]["prefix"], [1] * 16)
            np.save(out / "caserep3-1.npy", np.eye(5, dtype=np.float32)[4])
            with self.assertRaisesRegex(ValueError, "disagree"):
                analyze(out)

    def test_cohorts(self):
        self.assertEqual(make_plan("n2c4")["n2c4cap"]["rows"], [0, 1, 2, 4])
        self.assertEqual(len(make_plan("c8")), 5)
        self.assertEqual(make_plan("chunk")["chunkrep3"]["lengths"]["7"], 1)

    def test_worker_capture_sampling_and_unhook(self):
        class Sampler:
            def __call__(self, logits, batch):
                return NS(sampled_token_ids=logits.argmax(dim=1)[:, None])

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NATIVE_BATCH_OUT=tmp):
            out = Path(tmp)
            core = range(1, 2)
            owner = NS(prefix="owner", kv_cache=torch.zeros(4, 2, dtype=torch.bfloat16))
            visits = [(0, 0), (1, 0), (1, 1), (1, 2), (2, 0)]

            class Metadata:
                num_actual_tokens = 256
                scheduler_metadata = torch.tensor([3, 0, 3774])

            meta = Metadata()
            inkling = NS(
                Inkling2AttentionMetadata=Metadata,
                rel_decode_attention=lambda **kw: None,
                rel_attention=lambda **kw: None,
            )

            def layer(i, depth, *args):
                if (i, depth) == (1, 2):
                    self.assertEqual(meta.scheduler_metadata[0], 3)
                inkling.rel_decode_attention(num_splits=1)
                return 7

            inner = NS(
                layers=[NS(conv_states=[owner] * 3) for _ in range(3)],
                loop_core=core,
                config=NS(num_loop_passes=3),
                _run_layer=layer,
            )
            tables = (torch.tensor([[1] * 8, [2] * 8], dtype=torch.int32),)
            writes = (128 + torch.arange(256))[None, :]

            def prepare(batch):
                return tables, writes

            runner = NS(
                model_config=NS(get_vocab_size=lambda: 3),
                model_state=NS(prepare_attn=lambda: {"owner": meta}),
                req_states=NS(
                    max_num_reqs=2, free_indices=[0, 1], req_id_to_index={}, index_to_req_id={}
                ),
                sampler=Sampler(),
                get_model=lambda: NS(model=inner),
                prepare_attn=prepare,
                kv_cache_config=NS(
                    kv_cache_groups=[
                        NS(
                            layer_names=["owner"],
                            kv_cache_specs={"owner": "test"},
                            block_size=128,
                            uses_slot_mapping=True,
                            sliding_window_reach=0,
                        )
                    ]
                ),
            )
            observer = Round5NativeObserver()
            observer.model_runner = runner

            def allocate(req_id):
                state = runner.req_states
                idx = state.free_indices.pop()
                state.req_id_to_index[req_id] = idx
                state.index_to_req_id[idx] = req_id

            runner.req_states.add_request = allocate
            (out / "waves.json").write_text(json.dumps({"test": {}}))
            with patch.dict(sys.modules, {"vllm.models.inkling2.nvidia": NS(attention=inkling)}):
                observer.round5_observe(True, "test")
            ids = ["nb-test-r1end", "nb-test-r0end"]
            for rid in ids:
                runner.req_states.add_request(rid)
            self.assertEqual(json.loads((out / "test-initial-slots.json").read_text()), [0, 1])
            fixed = [list(range(128)), list(range(20, 148))]
            batch = NS(
                req_ids=ids,
                idx_mapping_np=np.array([1, 0]),
                num_tokens=256,
                num_tokens_after_padding=256,
                query_start_loc_np=np.array([0, 128, 256]),
                input_ids=torch.tensor(fixed[1] + fixed[0]),
                positions=torch.arange(128).repeat(2),
                seq_lens=torch.tensor([128, 128]),
                logits_indices=torch.tensor([127, 255]),
                cu_num_logits_np=np.array([0, 1, 2]),
            )
            observed_tables, observed_writes = runner.prepare_attn(batch)
            runner.model_state.prepare_attn()
            self.assertIs(tables, observed_tables)
            self.assertIs(writes, observed_writes)
            for i, p in visits:
                self.assertEqual(inner._run_layer(i, p, torch.zeros(2, 256, 8)), 7)
            logits = torch.tensor([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0]])
            runner.sampler(logits, batch)
            observer.round5_observe(False)
            self.assertIs(runner.prepare_attn, prepare)
            self.assertIs(inner._run_layer, layer)
            step = json.loads((out / "worker.jsonl").read_bytes())
            reads = [e for e in step["attention_consumers"] if e["event"] == "read"]
            self.assertEqual(reads, [dict(event="read", visit=[1, 2], plan=0)])
            self.assertEqual(
                sum(e["event"] == "kernel" for e in step["attention_consumers"]), len(visits)
            )
            self.assertEqual(step["samples"][0]["request_row"], 1)
            np.testing.assert_array_equal(
                np.load(out / step["samples"][0]["file"]), logits[1].numpy()
            )
            (out / "test.json").write_text(
                json.dumps([dict(row=0, tokens=[2]), dict(row=1, tokens=[1])])
            )
            model = observer.round5_model_geometry()
            args = (
                out,
                "test",
                dict(rows=[0, 1], lengths={"0": 1, "1": 1}),
                fixed,
                [step],
                [[[0, 128], [1, 128]]],
                model,
            )
            self.assertEqual(len(inspect_wave(*args)), 1)
            tables_path = out / step["tables"]
            saved = tables_path.read_bytes()
            corrupt = writes.numpy().copy()
            corrupt[0, 0] += 1
            np.savez(tables_path, writes=corrupt, group0=tables[0].numpy())
            with self.assertRaisesRegex(ValueError, "write slots"):
                inspect_wave(*args)
            tables_path.write_bytes(saved)
            step["samples"][0]["token_row"] = 127
            with self.assertRaisesRegex(ValueError, "disagree"):
                inspect_wave(*args)
            step["visits"].pop()
            with self.assertRaisesRegex(ValueError, "layer sequence"):
                inspect_wave(*args)
            (out / "fixed-prefixes.json").write_text(json.dumps([[0], [2]]))
            batch.req_ids = ["nb-forced-r1end", "nb-forced-r0end"]
            observer.round5_observe(True)
            try:
                runner.prepare_attn(batch)
                runner.model_state.prepare_attn()
                result = runner.sampler(logits, batch)
                self.assertEqual(result.sampled_token_ids.flatten().tolist(), [2, 0])
            finally:
                observer.round5_observe(False)
            captured = json.loads((out / "worker.jsonl").read_text().splitlines()[-1])["samples"]
            self.assertEqual((captured[0]["chosen"], captured[0]["forced"]), (2, 0))
