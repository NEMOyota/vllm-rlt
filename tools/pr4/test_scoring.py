"""No GPU required. Synthetic inputs exercise the scoring and rejection paths."""

import copy
import unittest

from aggregate import (
    BASE,
    EARLY,
    PRIMARY,
    SCOPE,
    W,
    effects,
    med,
    perf,
    qualify,
)


def fixture():
    raw = []
    for phase, labels, arms in SCOPE:
        for name in labels:
            n = (
                int(name.split("-n")[1])
                if name in W
                else {
                    "CB8": 32,
                    "V8": 32,
                    "Mixed-C8": 8,
                    "one-long": 7,
                    "arrivals": 7,
                    "pressure": 16,
                    "refill-long": 15,
                    "refill-short": 14,
                    "active": 7,
                }[name]
            )
            for arm in arms:
                for rep in range(3):
                    metrics = {k: 100.0 for k in BASE + EARLY}
                    raw.append(
                        dict(
                            phase=phase,
                            workload=name,
                            arm=arm,
                            rep=rep,
                            failed=0,
                            invalid_lengths=0,
                            output_tokens=n * 100,
                            wall_s=n,
                            requests=n,
                            input_sha="test-manifest-" + str(rep),
                            **metrics,
                        )
                    )
    return raw


class Scoring(unittest.TestCase):
    def test_all_groups_and_directions(self):
        summary, groups = qualify(fixture())
        _, gates = effects(summary, groups)
        self.assertEqual(len(gates), 140)
        self.assertEqual(set(x["metric"] for x in gates), set(PRIMARY))
        self.assertTrue(all(r["verdict"] == "PASS" for r in gates))
        self.assertEqual(perf(10, 20, "output_tps"), 2)
        self.assertEqual(perf(10, 20, "tpot_p95_ms"), 0.5)

    def test_rounding_cannot_turn_into_a_pass(self):
        data = fixture()
        for row in data:
            if row["arm"] == "G2" and row["workload"] == W[0]:
                row["ttft_p95_ms"] = 100 / 0.949999
                row["ttft_p50_ms"] = 100 / 0.950001
        _, gates = effects(*qualify(data))
        failed = [r for r in gates if r["verdict"] == "FAIL"]
        self.assertEqual([r["metric"] for r in failed], ["ttft_p95_ms"])

    def test_missing_and_failed_are_open(self):
        data = fixture()
        data[0]["failed"] = 1
        self.assertEqual(sum(r["verdict"] == "BLOCKED" for r in effects(*qualify(data))[1]), 10)
        self.assertIsNone(med([{"x": 55}, {"x": 56}, {"x": ""}], "x"))
        self.assertIsNone(perf(40, None, "output_tps"))

    def test_missing_window_duplicate_window_or_changed_input_rejected(self):
        data = fixture()
        with self.assertRaises(AssertionError):
            qualify(data[:-1])
        for key, value in [("rep", 1), ("input_sha", "different"), ("wall_s", 99999)]:
            bad = copy.deepcopy(data)
            bad[0][key] = value
            with self.assertRaises(AssertionError):
                qualify(bad)

    def test_ratio_of_medians(self):
        data = fixture()
        for row in data:
            if row["workload"] == W[-1]:
                row["ttft_p50_ms"] = ([12, 100, 300] if row["arm"] == "A" else [60, 50, 200])[
                    row["rep"]
                ]
        _, gates = effects(*qualify(data))
        entry = next(
            r
            for r in gates
            if r["workload"] == W[-1] and r["metric"] == "ttft_p50_ms" and r["arm"] == "G2"
        )
        self.assertAlmostEqual(entry["attainment"], 100 / 60)


if __name__ == "__main__":
    unittest.main()
