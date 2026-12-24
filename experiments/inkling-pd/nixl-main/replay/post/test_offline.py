"""No PyTorch, model, GPU, API key, or external storage is required."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from generation import same_length_error
from leases import evaluate
from reduce import compare, ratio, med, q, times, RATIOS, EXTRAS, aggregate
from trace_reduce import extract, merge
from transfers import predict


class Offline(unittest.TestCase):
    def test_ratio(self):
        self.assertEqual(ratio(100, 95, "tps"), 95)
        self.assertEqual(ratio(95, 100, "ttft_p50"), 95)
        self.assertEqual(ratio(95, 100, "tpot_p95"), 95)
        self.assertIsNone(ratio(0, 120, "tps"))
        self.assertIsNone(med([None, float("nan")]))

    def test_raw_precision(self):
        def pair(test, valid=True):
            first = dict.fromkeys(RATIOS + EXTRAS, 100.0)
            first.update(valid=True)
            cells = {
                ("A", "W1"): first,
                ("G", "W1"): {**first, "tps": test, "valid": valid},
            }
            return compare(cells, [])[0]

        self.assertEqual(pair(95)["threshold_status"], "PASS")
        self.assertEqual(pair(94.999)["threshold_status"], "FAIL")
        self.assertEqual(pair(102, False)["threshold_status"], "INCOMPLETE")
        self.assertEqual(pair(None)["threshold_status"], "INCOMPLETE")

    def test_quantiles(self):
        self.assertAlmostEqual(q([0, 1, 2, 10], 95), 8.8)
        self.assertIsNone(q([], 95))
        rows = [
            dict(
                arm="G",
                case="W1",
                round=j + 1,
                tps=value,
                offered=5,
                completed=5,
                itl_valid=5,
                failed=0,
                ttft_p95=1000 / value,
            )
            for j, value in enumerate([10, 100, 210])
        ]
        r = aggregate(rows)["G", "W1"]
        self.assertTrue(r["valid"])
        self.assertEqual(r["tps"], 100)
        self.assertEqual(r["ttft_p95"], 10)
        rows[1]["failed"] = 1
        self.assertFalse(aggregate(rows)["G", "W1"]["valid"])
        self.assertFalse(aggregate(rows[2:])["G", "W1"]["valid"])
        with self.assertRaises(AssertionError):
            aggregate(rows + rows)

    def test_no_split_tokens(self):
        r = dict(
            start=100.0,
            finish=100.2,
            status="PASS",
            events=[[100.01, 1], [100.04, 2], [100.19, 1]],
            ids=[2, 4, 5, 6],
        )
        vals, gaps, merged = times(r)
        self.assertAlmostEqual(vals["tpot"], 60)
        self.assertTrue(merged)
        self.assertEqual(gaps, [])
        self.assertNotIn("gap1", vals)
        r["events"][1][1] = 1
        with self.assertRaises(AssertionError):
            times(r)

    def test_read_pages(self):
        cfg = {
            "groups": [[16, 2097152, 8]] * 6 + [[64, 2097152, 8]] * 6,
            "reach": [3] * 6 + [1023] * 5 + [0],
        }
        for n, mb in [(32, 24), (128, 36), (512, 108), (513, 132), (4096, 300)]:
            count, total, raw = predict(cfg, n)
            self.assertEqual(total, mb * 2**20)
            self.assertEqual(count * 8, raw)

    def test_late_done(self):
        ack = dict(
            case="c",
            t=110,
            role="D",
            action="accepted",
            rid="r1",
            admitted=True,
            pages=[5],
        )
        poll = dict(
            case="c",
            t=130,
            role="worker",
            action="poll",
            rid="r1",
            state="PROC",
            start=109,
        )
        for start, status, rid, valid in [
            (109, "PROC", "r1", 0),
            (111, "DONE", "r1", 0),
            (111, "PROC", "r2", 0),
            (111, "PROC", "r1", 1),
        ]:
            value = evaluate(
                [ack, {**poll, "start": start, "rid": rid, "state": status}], "c"
            )
            self.assertEqual(value["late_proc"], valid)

    def test_not_ready(self):
        base = dict(case="c", role="D", rid="r", status="RUNNING")
        step = {**base, "action": "first", "t": 60}
        ack = {**base, "action": "receipt", "failed": False, "t": 75}
        self.assertIn("first_before_ready", evaluate([step, ack], "c")["bad"])
        self.assertFalse(evaluate([{**step, "t": 80}, ack], "c")["bad"])

    def test_prefix(self):
        self.assertIsNone(same_length_error([2, 3], [2, 3]))
        self.assertEqual(same_length_error([2], [2, 3]), 1)
        self.assertEqual(same_length_error([0, 3], [2, 3]), 0)

    def test_trace(self):
        def ev(cat, x, duration):
            return dict(cat=cat, ph="X", ts=x, dur=duration, name="x")

        ref = 11_222_333_000_000_000
        events = [
            ev("kernel", 10, 20),
            ev("kernel", 26, 13),
            ev("kernel", 125, 30),
            ev("gpu_memcpy", 32, 8),
            ev("kernel", 200, 10),
        ]
        events += [{**ev("cuda_runtime", 9, 12), "name": "cudaStreamSynchronize"}]
        doc = dict(baseTimeNanoseconds=ref, traceEvents=events)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.gz"
            p.write_bytes(gzip.compress(json.dumps(doc).encode()))
            r, t, _ = extract(p, ref, ref + 150000)
            self.assertEqual(r["kernel_calls"], 3)
            self.assertEqual(r["gpu_union_us"], 55)
            self.assertEqual(r["internal_gap_us"], 85)
            self.assertEqual(r["host_sync_us"], 12)
            self.assertEqual(r["gaps_ge50us"], 1)
        self.assertEqual(
            merge([(5, 13), (1, 5), (3, 6), (15, 17)]), [[1, 13], [15, 17]]
        )


if __name__ == "__main__":
    unittest.main()
