import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from descriptor_cost import summarize
from history_probe import history_variant
from matrix import cells
from nixl_case import layout
from service_case import make_plan, replay
from service_report import summarize as service_summary


class Harness(unittest.TestCase):
    def test_strided_live_history_and_restore_on_error(self):
        storage = torch.ones((5, 3, 2, 40), dtype=torch.bfloat16)
        cache = storage[..., 1:33]
        rows = [(3, 1), (1, 0)]
        ranges = [(0, 3), (3, 3), (6, 7), (13, 7)]
        for arm in ("pattern", "zero", "original", "effective_control"):
            with self.assertRaisesRegex(RuntimeError, "branch end"):
                with history_variant(cache, rows, {1, 3}, ranges, arm, control_channel=2):
                    mask = torch.zeros_like(storage, dtype=torch.bool)
                    for block, pos in rows:
                        if arm == "effective_control":
                            mask[block, :, pos, 3] = True
                        elif arm != "original":
                            mask[block, :, pos, 21:33] = True
                    self.assertTrue(torch.equal(storage != 1, mask))
                    raise RuntimeError("branch end")
            self.assertTrue(bool((storage == 1).all()))
        with self.assertRaisesRegex(ValueError, "unowned"):
            with history_variant(cache, rows, {1}, ranges, "zero"):
                self.fail("unowned page admitted")

    def test_layout_and_matrix(self):
        for count in (1, 12, 96, 528):
            for gaps in (False, True):
                for reverse in (False, True):
                    pools, views = layout(count*4, count, min(count, 8), gaps, reverse)
                    spans = {(r, i) for r, start, size in views for i in range(start, start+size)}
                    self.assertEqual(len(spans), count*4)
                    self.assertTrue(all(0 <= i < pools[r] for r,i in spans))
        matrix = list(cells())
        self.assertEqual(len(matrix), len(set(matrix)))
        self.assertEqual(sum(row[0] == "gate5" for row in matrix), 384)

    def test_request_errors_accounted(self):
        args = SimpleNamespace(arm="D", p="p", d="d", root="tmp", workers=2, rate=0, seed=1)
        def fake(p, d, root, mode, prompt, n, i, **kwargs):
            if i == 2:
                raise TimeoutError("timeout")
            return dict(tokens=[0]*n, ttft=.1, tpot=.1, itl=[.1]*(n-1),
                        first_p_to_first_d_s=.1)
        plan = make_plan("boundary", 4, 0, 1)
        buf = io.StringIO()
        self.assertEqual(replay(plan, args, fake, buf), 1)
        events = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(events[-1]["failed"], 1)
        self.assertEqual(sum(r["kind"] == "request" for r in events), 4)
        self.assertEqual(make_plan("mixed", 4, 4, 1), make_plan("mixed", 4, 4, 1))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"service.jsonl"
            path.write_text(buf.getvalue(), encoding="utf8")
            report = service_summary(path)
            self.assertEqual(report["failure_fraction"], .25)
            self.assertEqual(report["ttft_s"]["n"], 3)
            self.assertTrue(report["request_p99_exploratory"])

    def test_cost_units_and_truncation(self):
        meta = dict(kind="setup", kib=1, requested_desc=1, regions=1, gaps=False, remap=False)
        read = dict(kind="read", phase="hot", bytes=1024, desc=1, submit_to_observed_done_ns=1024,
                    native_xfer_us=1, native_post_us=0.3, create_handle_ns=200)
        with tempfile.TemporaryDirectory() as temp:
            sample = Path(temp) / "sample.jsonl"
            sample.write_text(json.dumps(meta)+"\n"+json.dumps(read)+"\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "missing completion"):
                list(summarize(sample))
            with sample.open("a", encoding="utf8") as f:
                print(json.dumps(dict(kind="end", expected_reads=1)), file=f)
            row, = summarize(sample)
            self.assertEqual(row["effective_p50_GBps"], 1)
            self.assertEqual(row["host_p50_us"], 1.024)


if __name__ == "__main__":
    unittest.main()
