"""Phase A evidence and Phase B0 controls on archived hardware observations."""

import json
import unittest
import zipfile
from pathlib import Path

from native_batch_controls import geometry

RESULTS = Path(__file__).resolve().parent / "results"


class Round5DesignTests(unittest.TestCase):
    def test_historical_targets(self):
        m = json.loads((RESULTS / "round5-design/history.json").read_bytes())
        for i, output, ref, pd, hashes, replay in (
            (1, 16, 220, 150644, 31, [220, 150644]),
            (4, 5, 68583, 799, 0, [799, 799]),
        ):
            target = m["targets"][str(i)]
            natural = m["round4_natural"]["8"][i]
            self.assertEqual(natural["reference"][:output], natural["received"][:output])
            self.assertEqual((natural["reference"][output], natural["received"][output]), (ref, pd))
            self.assertEqual(target["position"], 127 + output)
            self.assertEqual(target["round3_fixed_hash_differences"], hashes)
            self.assertEqual([r["sampled"] for r in target["round3_fixed_at_position"]], replay)
        self.assertNotIn(4, m["client_cohorts"]["4"])
        self.assertEqual(
            m["round4_natural"]["4"][1]["reference"], m["round4_natural"]["8"][1]["received"]
        )

    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(RESULTS / "native-batch-h100/evidence.zip") as z:
            cls.fixed = json.loads(z.read("prompts.json"))
            cls.samples = {
                r["wave"]: r for r in map(json.loads, z.read("samples.jsonl").splitlines())
            }
            cls.steps = list(map(json.loads, z.read("steps.jsonl").splitlines()))
            cls.summary = json.loads(z.read("summary.json"))["waves"]

    def measured(self, wave):
        return geometry(
            [r for r in self.steps if r["wave"] == wave],
            self.samples[wave],
            self.fixed,
            self.summary[wave]["width"],
            wave,
        )

    def test_equal_logits_and_width_do_not_certify_geometry(self):
        b, c = self.measured("b0"), self.measured("c0")
        self.assertEqual(b[0]["padded"], c[0]["padded"])
        self.assertEqual(self.summary["b0"]["fp32_sha256"], self.summary["c0"]["fp32_sha256"])
        self.assertNotEqual(b[0]["order"], c[0]["order"])
        self.assertNotEqual(b, c)

    def test_equal_target_step_does_not_certify_whole_wave(self):
        self.assertEqual(self.measured("d3"), self.measured("e7"))
        self.assertNotEqual(self.summary["d3"]["width"], self.summary["e7"]["width"])
        self.assertEqual(self.measured("a5"), self.measured("a10"))

    def test_wrong_physical_sample_index_rejected(self):
        wave = "b0"
        sample = dict(self.samples[wave], logits_index=127)
        with self.assertRaisesRegex(ValueError, "sampling row"):
            geometry([s for s in self.steps if s["wave"] == wave], sample, self.fixed, 4, wave)
