import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from round5_handoff_probe import capture_geometry
from round5_state import gather_state


class WorkerFixtures(unittest.TestCase):
    def setUp(self):
        a, b = "cmpl-qualhist4end", "cmpl-qualhist1end"
        self.batch = NS(
            req_ids=[a, b],
            seq_lens=torch.tensor([3, 3]),
            num_tokens=3,
            num_tokens_after_padding=4,
            query_start_loc_np=[0, 1, 3],
            logits_indices=torch.tensor([0, 2]),
            positions=torch.tensor([2, 1, 2, 0]),
            input_ids=torch.tensor([7, 8, 9, 0]),
            idx_mapping_np=[3, 7],
        )
        self.spans = {
            a: NS(token_start=2, token_end=3, prefill=False, depth=1),
            b: NS(token_start=1, token_end=3, prefill=True, depth=1),
        }
        self.table = torch.tensor([[5, 2], [3, 1]])
        self.slots = torch.tensor([[4, 7, 2, -1]])
        self.group = NS(
            uses_slot_mapping=True,
            block_size=2,
            sliding_window_reach=2,
            layer_names=["attn"],
            kv_cache_specs={"attn": NS(page_size_bytes=4)},
        )

    def record(self):
        return capture_geometry(self.batch, [self.table], self.slots, self.spans, [self.group])

    def test_real_rows_and_nonzero_offsets(self):
        r = self.record()
        self.assertEqual(r["order"], [4, 1])
        self.assertEqual(r["rows"][1]["token_rows"], [1, 3])
        self.assertEqual(r["rows"][1]["groups"][0]["slots"], [7, 2])

    def test_reject_wrong_slot_and_stale_span(self):
        self.slots[0, 1] = 8
        with self.assertRaisesRegex(ValueError, "slot mapping"):
            self.record()
        self.slots[0, 1] = 7
        self.batch.positions[1] = 0
        with self.assertRaisesRegex(ValueError, "actual span"):
            self.record()

    def test_logical_rows_survive_different_physical_pages(self):
        row = self.record()["rows"][1]
        cache = torch.arange(12).to(torch.bfloat16).reshape(6, 1, 2, 1)

        def read(c):
            native = NS(
                engine_id="P",
                tp_rank=0,
                kv_caches_base_addr={"P": [[c.data_ptr()]]},
                _group_region_indices=[[0]],
                region_num_blocks=[6],
                block_len_per_layer=[4],
                block_stride_per_layer=[4],
            )
            r = NS(
                _inkling_transfer=NS(kv_connector=NS(connector_worker=native)),
                device=c.device,
                kv_cache_config=NS(
                    kv_cache_groups=[self.group], transfer_group_index_by_layer={"attn": 0}
                ),
                kv_caches_by_layer={"attn": c},
            )
            return gather_state(r, row, 3)

        x, m = read(cache)
        remapped = cache.clone()
        remapped[[5, 4]] = cache[[3, 1]]
        row["groups"][0]["blocks"] = [5, 4]
        y, n = read(remapped)
        self.assertTrue(torch.equal(x["attn"], y["attn"]))
        self.assertEqual((m["attn"]["descriptors"], n["attn"]["descriptors"]), ([3, 1], [5, 4]))
        row["groups"][0]["blocks"] = [4, 4]
        with self.assertRaisesRegex(ValueError, "aliased"):
            read(remapped)
        row["groups"][0]["blocks"] = [0, 4]
        with self.assertRaisesRegex(ValueError, "missing live"):
            read(remapped)

    def test_native_snapshots_do_not_need_nixl(self):
        view = torch.arange(12).to(torch.bfloat16).reshape(6, 1, 2, 1)
        runner = NS(
            kv_cache_config=NS(kv_cache_groups=[self.group]),
            device=view.device,
            kv_caches_by_layer={"attn": view},
        )
        states, layout = gather_state(runner, self.record()["rows"][1], 3, native_descriptors=False)
        self.assertEqual(states["attn"].flatten().tolist(), [7, 2])
        self.assertIsNone(layout["attn"]["descriptors"])


class Round5Controls(unittest.TestCase):
    def test_ordered_admission_delegates_once(self):
        import tempfile
        from unittest.mock import patch

        from round5_wave_schedule import OrderedWave

        class Base:
            def add_request(self, r):
                self.order.append(r.request_id)

        class Scheduler(OrderedWave, Base):
            pass

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", RLT_QUAL_OUTPUT=tmp, RLT_PD_ROLE="decode"),
        ):
            s = Scheduler()
            s.order = []
            for i in reversed(range(1, 8)):
                s.add_request(NS(request_id=f"round5-qualhist{i}end"))
            self.assertFalse(s.order)
            s.add_request(NS(request_id="round5-qualhist0end"))
            self.assertEqual(s.order, [f"round5-qualhist{i}end" for i in range(8)])
            with self.assertRaises(ValueError):
                s.add_request(NS(request_id="round5-qualhist0end"))

    def test_three_arm_mismatch_preserves_first_different_step(self):
        from round5_three_arm import compare_steps

        a = [("CORE1", {"order": [1, 4], "tokens": [12, 10]})]
        self.assertIsNone(compare_steps(a, a))
        self.assertEqual(
            compare_steps(a, [("CORE1", {"order": [4, 1], "tokens": [12, 10]})])["field"], "order"
        )
        self.assertEqual(compare_steps(a, [])["field"], "step_count")

    def test_handoff_ties_all_owners_to_exact_read(self):
        import json
        import tempfile

        from round5_pd_wave import compare_pair
        from safetensors.torch import save_file

        names = [
            f"model.layers.{i}.{k}" + (f".pass{p}" if p else "")
            for i in range(24)
            for p in range(3 if 6 <= i < 18 else 1)
            for k in ("attn", "conv_state")
        ]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for role, delta in (("prefill", 0), ("decode", 99)):
                f = out / f"round5-{role}" / "request-1"
                f.mkdir(parents=True)
                data = {
                    name: torch.full((1, 1, 1), i, dtype=torch.bfloat16)
                    for i, name in enumerate(names)
                }
                save_file(data, str(f / "state.safetensors"))
                layout = {
                    name: dict(
                        descriptors=[i + delta],
                        region_start=i + delta - 1,
                        region_blocks=2,
                        block_stride_bytes=2,
                        transfer_group=i // 8,
                        first=127,
                        end=128,
                        ranges=None,
                        group=i // 8,
                        page_bytes=2,
                        block_size=1,
                    )
                    for i, name in enumerate(names)
                }
                (f / "map.json").write_text(
                    json.dumps(
                        dict(
                            ns=9 if role == "decode" else 1,
                            role=role,
                            row={"rid": role, "request": 1},
                            layout=layout,
                        )
                    )
                )
            plan = dict(
                rid="decode",
                producer="prefill",
                engine="P0",
                generation=2,
                local=[[1]] * 12,
                remote=[[1]] * 12,
            )
            (out / "round5-decode/read-plan-1.json").write_text(json.dumps(plan))
            (out / "receipt-1.json").write_text(
                json.dumps(
                    dict(
                        transfer=dict(
                            remote_request_id="prefill",
                            remote_engine_id="P0",
                            remote_registration_generation=2,
                            remote_block_ids=plan["remote"],
                        )
                    )
                )
            )
            rows = [
                dict(event="request", ns=1, ticket="T", role=r, rid=r)
                for r in ("prefill", "decode")
            ]

            def event(kind, t, **kw):
                return dict(event=kind, ns=t, role="decode", rid="decode", transfer="read", **kw)

            rows.extend(
                [
                    event(
                        "handle",
                        2,
                        producer="prefill",
                        remote=list(range(96)),
                        local=list(range(99, 195)),
                    ),
                    event("submit", 3),
                    event("state", 4, state="DONE"),
                    event("telemetry", 5, bytes=192, count=96),
                    event("finished_recving", 6),
                ]
            )
            f = out / "events-1.jsonl"

            def write():
                f.write_text("\n".join(map(json.dumps, rows)))

            write()
            self.assertEqual(compare_pair(out, 1, "T")["word_mismatches"], {})
            data[names[0]].fill_(31)
            save_file(data, str(out / "round5-decode/request-1/state.safetensors"))
            self.assertEqual(compare_pair(out, 1, "T")["word_mismatches"], {names[0]: 1})
            rows[2]["local"].reverse()
            write()
            with self.assertRaisesRegex(ValueError, "descriptor"):
                compare_pair(out, 1, "T")


class LayerTraceTests(unittest.TestCase):
    def test_first_boundary_joins_real_row_and_preserves_input_before_mutation(self):
        from tempfile import TemporaryDirectory

        from round5_layers import first_boundary, target_rows, trace_layer
        from safetensors.torch import load_file

        visits = (
            [(i, 0) for i in range(6)]
            + [(i, p) for p in range(3) for i in range(6, 18)]
            + [(i, 0) for i in range(18, 24)]
        )
        targets = target_rows([4, 1], [0, 1, 3], [0, 142, 143])
        self.assertEqual(targets, [(1, 143, 2)])
        with TemporaryDirectory() as temp:
            a, b = (Path(temp) / name for name in ("colocated", "decode"))
            for folder in (a, b):
                stack = torch.zeros((2, 3, 2), dtype=torch.bfloat16)
                for i, p in visits:

                    def execute(layer, depth, tensor, blocks, inputs, bank):
                        if folder == b and (layer, depth) == (7, 1):
                            tensor[0, 2, 1] = 1
                        return blocks, tensor[:1]

                    trace_layer(execute, folder, targets, i, p, stack, 0, None, None)
            report = first_boundary(a / "layers-1-143", b / "layers-1-143")
            self.assertEqual(report["point"], {"layer": 7, "depth": 1, "tensor": "out.stack"})
            observed = load_file(str(b / "layers-1-143/layer-7-pass-1.safetensors"))
            self.assertEqual(observed["in.stack"].sum().item(), 0)
            self.assertEqual(observed["out.stack"].sum().item(), 1)
            (b / "layers-1-143/layer-7-pass-1.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                first_boundary(a / "layers-1-143", b / "layers-1-143")


class PhysicalReplayTests(unittest.TestCase):
    def test_page_relocation_preserves_reuse_across_steps(self):
        from round5_replay import signatures

        def step(a, b):
            return dict(
                rows=[
                    dict(
                        rid="local",
                        request=1,
                        groups=[dict(blocks=[a, b], slots=[b * 16 + 3], block_size=16)],
                    )
                ]
            )

        a = signatures([step(4, 5), step(5, 7)])
        self.assertEqual(a, signatures([step(14, 15), step(15, 17)]))
        self.assertNotEqual(a, signatures([step(14, 15), step(16, 17)]))

    def test_scheduler_applies_budget_and_keeps_connector_only_steps(self):
        import json
        import tempfile
        from unittest.mock import patch

        from round5_wave_schedule import OrderedWave

        span = NS(
            request_id="cmpl-round5-qualhist1end",
            token_start=127,
            token_end=128,
            depth=2,
            sample=True,
            prefill=False,
        )

        class Base:
            def schedule(self, *, compute):
                self.budget_used = self.max_num_scheduled_tokens
                return NS(op=NS(name="CODA"), spans=[span] if compute else [])

        class TestScheduler(OrderedWave, Base):
            pass

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", RLT_QUAL_OUTPUT=tmp, RLT_PD_ROLE="decode"),
        ):
            scheduler = TestScheduler()
            scheduler.wave_started = True
            scheduler.max_num_scheduled_tokens = 512
            scheduler.plan = [dict(spans=[dict(start=127, end=128)])]
            scheduler.schedule(compute=False)
            self.assertFalse(scheduler.schedule_path.exists())
            self.assertEqual((scheduler.cursor, scheduler.max_num_scheduled_tokens), (0, 512))
            scheduler.schedule(compute=True)
            self.assertEqual(
                (scheduler.cursor, scheduler.budget_used, scheduler.max_num_scheduled_tokens),
                (1, 1, 512),
            )
            self.assertEqual(
                json.loads(scheduler.schedule_path.read_text())["spans"][0]["request"], 1
            )


class CheckpointRegressions(unittest.TestCase):
    def test_read_segments_follow_both_native_runs_per_handle(self):
        from round5_pd_wave import count_read_segments

        pairs = [
            (s, d) for s, d in zip((1, 2, 3, 4, 5, 6, 7), (8, 9, 10, 11, 13, 14, 15), strict=True)
        ]
        geometry = {p: (0, 0, 4, 4, 4) for p in pairs}
        self.assertEqual(count_read_segments(pairs, geometry), (2, 28))
        geometry[pairs[1]] = (0, 0, 4, 4, 8)
        self.assertEqual(count_read_segments(pairs, geometry), (4, 28))
        geometry[pairs[3]] = (3, 11, 4, 4, 4)
        self.assertEqual(count_read_segments(pairs, geometry), (5, 28))
        self.assertEqual(count_read_segments(pairs[:1], geometry), (1, 4))

    def test_144_pages_grouped_in_96_native_segments(self):
        from round5_pd_wave import count_read_segments

        pairs, geometry = [], {}
        size = 256 * 1024
        for owner in range(96):
            start = 4096 * (owner % 8)
            for block in range(1 + int(owner < 48)):
                src = start + 10 * owner + 1 + block
                dst = start + 10 * owner + 6 + block
                pairs.append((src, dst))
                geometry[src, dst] = (start, start, size, size, size)
        self.assertEqual(len(pairs), 144)
        self.assertEqual(count_read_segments(pairs, geometry), (96, 36 << 20))

    def test_idle_slot_restore_retains_physical_indices_and_refuses_live_state(self):
        from round5_native_probe import replay_idle_slots

        pool = NS(max_num_reqs=4, req_id_to_index={}, index_to_req_id={}, free_indices=[2, 0, 3, 1])
        recorded = [1, 0, 3, 2]
        self.assertEqual(replay_idle_slots(pool, recorded), [2, 0, 3, 1])
        self.assertEqual(pool.free_indices, recorded)
        with self.assertRaises(ValueError):
            replay_idle_slots(pool, [0, 1, 1, 2])
        pool.index_to_req_id[2] = "active"
        with self.assertRaises(ValueError):
            replay_idle_slots(pool, recorded)
