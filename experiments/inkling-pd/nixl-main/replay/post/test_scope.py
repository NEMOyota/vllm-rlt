import unittest
from reconcile import (
    intended,
    select,
    gate_summary,
    scope_keys,
    EXPECTED_SHA,
    check_sha,
    read,
)
from pathlib import Path
from reduce import compare, RATIOS, EXTRAS
from phase import clipped_totals, boundaries
from trace_reduce import merge
from components import elapsed_split


class Target(unittest.TestCase):
    def test_scope(self):
        w = ["W" + str(n) for n in range(14)]
        controls = ["test" + str(n) for n in range(14)]
        rows = [
            name + "-" + str(j)
            for j in range(3)
            for name in ((w + controls)[::-1] if j == 1 else (controls + w))
        ]
        for a in ("A", "G", "F", "S", "H"):
            x = intended("w2" if a == "G" else "one", a, rows)
            y = intended("final", a, rows)
            self.assertEqual(len(x), 68 if a == "G" else 28)
            self.assertEqual(len(y), 14 if a == "G" else 28)
            self.assertEqual(list(filter(select, x + y)), list(filter(select, rows)))
            self.assertEqual(len(set(filter(select, x + y))), 56)
        with self.assertRaises(AssertionError):
            intended("one", "B", rows)

    def test_clean_replay(self):
        path = Path(__file__).with_name("original-plan.json")
        self.assertEqual(check_sha(path), EXPECTED_SHA["w2"])
        matrix = read(path)
        for arm in "AGSFH":
            rows = matrix["formal"][arm]
            x = scope_keys("w2" if arm == "G" else "one", arm, rows, True)
            y = scope_keys("final", arm, rows, True)
            self.assertEqual(x + y, [k for k in rows if select(k)])
            self.assertEqual(len(x + y), 56)
            self.assertEqual(len(set(x + y)), 56)

    def test_incomplete_case(self):
        schema = dict.fromkeys(RATIOS + EXTRAS, 100)
        records = [
            dict(
                schema,
                arm=a,
                case="W5-c8-n64",
                round=r,
                failed=int(a == "F" and r == 1),
            )
            for a in ["F", "S"]
            for r in (1, 2, 3)
        ]
        pairs = compare(
            {(a, "W5-c8-n64"): dict(schema, valid=a == "S") for a in ["F", "S"]},
            records,
        )
        g = gate_summary(pairs)["F/S"]
        self.assertEqual(g["incomplete"], ["W5-c8-n64"])
        self.assertEqual(g["rows"], 0)
        self.assertEqual(g["gate"], 0)
        self.assertEqual(g["scored_metrics"], 0)
        self.assertEqual(g["round_measurements_over_95"], 10)
        self.assertEqual(g["missed"], 0)

    def test_length_and_time(self):
        x = dict(tokens=8, ttft=2, gap1=4, rest_tpot=1, e2e=12)
        y = dict(tokens=6, ttft=5, gap1=1, rest_tpot=3, e2e=18)
        eq = elapsed_split(x, y)
        self.assertEqual(
            [
                eq[k]
                for k in (
                    "delta_ttft",
                    "delta_gap",
                    "delta_later_time",
                    "delta_output_length_time",
                    "delta_e2e",
                )
            ],
            [3, -3, 10, -4, 6],
        )
        self.assertEqual(elapsed_split(y, x)["delta_later_time"], -10)
        with self.assertRaises(AssertionError):
            elapsed_split(x, dict(y, tokens=2))
        with self.assertRaises(AssertionError):
            elapsed_split(x, dict(y, e2e=16))

    def test_clipped(self):
        a = {
            "bands": {"kernel": [[5, 8], [15, 22]], "copy": [[2, 6], [7, 9], [15, 18]]},
            "graph_apis": [["cudaGraphLaunch", 9, 10], ["cudaGraphLaunch", 20, 21]],
            "clocks": [[3, 4, None, 0], [7, 8, "prelude", 1]],
        }
        x = clipped_totals(a, 3, 20)
        self.assertEqual(
            [
                x[k]
                for k in (
                    "visible_us",
                    "gpu_active_us",
                    "internal_gap_us",
                    "graph_api",
                    "model_steps",
                    "ctrl_steps",
                    "first_submit_us",
                )
            ],
            [17, 11, 6, 1, 1, 1, 7],
        )
        self.assertEqual(
            dict(
                (n, (l0, m))
                for n, l0, m in boundaries(
                    dict(first_us=5, e2e_us=10, first_decode_us=3)
                )
            )["remaining_decode"],
            (8, 10),
        )

    def test_legs(self):
        self.assertEqual(merge([(2, 8), (3, 9), (11, 12)]), [[2, 9], [11, 12]])


if __name__ == "__main__":
    unittest.main()
