import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
from round5_cancel import windows
from round5_tensor import localize, metrics
from test_round5_geometry import fixture


class AnalysisTests(unittest.TestCase):
    def test_first_observed_difference_requires_geometry(self):
        plan = fixture()
        plan["tensor_points"] = ["core0.in", "core0.out"]
        ref, pd = deepcopy(plan), deepcopy(plan)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for doc, name in ((ref, "ref"), (pd, "pd")):
                doc.update(kind="observed", run=name, tensors=[])
                for i, p in enumerate(plan["tensor_points"]):
                    filename = f"{name}-{i}.npy"
                    np.save(
                        folder / filename,
                        np.array([16256 + int(i == 1 and name == "pd")], dtype=np.uint16),
                    )
                    doc["tensors"].append(
                        dict(point=p, kind="hidden", dtype="bfloat16", file=filename)
                    )
            report = localize(plan, ref, pd, [folder, folder])
            self.assertEqual(report["last_equal"], "core0.in")
            self.assertEqual(report["first_different"], "core0.out")
            self.assertEqual(report["metrics"]["max_finite_abs"], 1 / 128)
            del pd["geometry"]["steps"][0]["attention"]
            self.assertEqual(
                localize(plan, ref, pd, [folder, folder])["status"], "UNMATCHED_GEOMETRY"
            )

    def test_masked_logits(self):
        a = np.array([3.0, 1.0, -np.inf], dtype=np.float32)
        b = np.array([2.0, 4.0, 0.0], dtype=np.float32)
        result = metrics(a, b, "float32", logits=True)
        self.assertEqual(result["neginf_mask_differences"], 1)
        self.assertEqual(result["observed"]["top2"], [1, 0])

    def test_abort_sampling_interval(self):
        events = [
            dict(event="submit", ns=1),
            dict(event="finish_request", status="FINISHED_ABORTED", ns=5),
            dict(event="proc_after_close", ns=6, sample_start_ns=4),
            dict(event="state", state="DONE", ns=8),
            dict(event="telemetry", bytes=123, ns=9),
        ]
        for e in events:
            e.update(role="decode", pid=5, rid="r1", transfer="t1")
        self.assertEqual(windows(events)[0]["outcome"], "NOT_EXERCISED")
        events[2]["sample_start_ns"] = 5
        self.assertEqual(windows(events)[0]["outcome"], "OVERLAP_OBSERVED")
        events[2]["transfer"] = "other"
        self.assertEqual(windows(events)[0]["outcome"], "NOT_EXERCISED")
