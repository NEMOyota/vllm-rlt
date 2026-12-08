"""Synthetic manifest tests. These observations do not come from a GPU."""

import unittest
from copy import deepcopy

from round5_geometry import verify


def layout(*shape):
    return dict(shape=list(shape), stride=[1] * len(shape), dtype="int32")


def fixture():
    stages = [
        dict(name=name, layers=[i])
        for i, name in enumerate(("PRELUDE", "CORE0", "CORE1", "CORE2", "CODA"))
    ]
    cohort = [dict(request=r, prompt=[10 + i], history=[20 + i]) for i, r in enumerate("abc")]

    def event(action, r, slot, generation):
        return dict(action=action, request=r, slot=slot, generation=generation)

    def step(i, requests, events):
        tokens, positions, spans = [], [], []
        for row, (r, pos, slot, epoch) in enumerate(requests):
            entry = cohort[ord(r) - ord("a")]
            tokens.append((entry["prompt"] + entry["history"])[pos])
            positions.append(pos)
            page = dict(
                pool="kv",
                physical=slot,
                block=0,
                owner=r,
                generation=epoch,
                offset=0,
                alias="backing0",
            )
            spans.append(
                dict(
                    request=r,
                    role="decode" if pos else "prefill",
                    slot=slot,
                    generation=epoch,
                    start=pos,
                    end=pos + 1,
                    rows=[row],
                    sample=[row, row],
                    pages={"core": [page]},
                    write_slots={"core": [dict(physical=slot, offset=pos)]},
                    short_conv=dict(
                        layout=layout(1),
                        channels=[0],
                        history_positions=list(range(pos)),
                        storage_offset=0,
                    ),
                )
            )
        return dict(
            index=i,
            events=events,
            active=[r[0] for r in requests],
            spans=spans,
            padded=3,
            tokens=tokens + [0],
            positions=positions + [0],
            logits_indices=[0, 1],
            layouts={k: layout(3) for k in ("tokens", "positions", "hidden")},
            visits=deepcopy(stages),
            attention=dict(
                query_offsets=[0, 1, 2],
                seq_lens=[p + 1 for p in positions],
                dispatch="eager",
                mask="causal",
                splits=[],
            ),
        )

    steps = [
        step(
            0,
            [("a", 0, 0, 0), ("b", 0, 1, 0)],
            [event("admit", "a", 0, 0), event("admit", "b", 1, 0)],
        ),
        step(
            1,
            [("a", 1, 0, 0), ("c", 0, 1, 1)],
            [event("retire", "b", 1, 0), event("admit", "c", 1, 1)],
        ),
    ]
    return dict(
        schema="round5.geometry.v1",
        kind="plan",
        run="plan",
        geometry=dict(
            cohort=cohort, groups=["core"], block_sizes={"core": 4}, stages=stages, steps=steps
        ),
    )


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.plan = fixture()
        self.capture, self.replay = deepcopy(self.plan), deepcopy(self.plan)
        for identifier, doc in (("first", self.capture), ("second", self.replay)):
            doc.update(kind="observed", run=identifier)

    def check(self):
        return verify(self.plan, self.capture, self.replay)

    def test_layout_accepts_consistent_physical_relocation_and_reuse(self):
        for step in self.replay["geometry"]["steps"]:
            for span in step["spans"]:
                span["pages"]["core"][0]["physical"] += 100
                span["write_slots"]["core"][0]["physical"] += 100
        self.assertEqual(self.check()["status"], "MATCHED_GEOMETRY")

    def test_output_is_separate(self):
        self.capture["outputs"], self.replay["outputs"] = {"argmax": [4]}, {"argmax": [5]}
        result = self.check()
        self.assertEqual(result["status"], "MATCHED_GEOMETRY")
        self.assertFalse(result["recorded_outputs_equal"])

    def test_missing_even_in_all_three(self):
        for doc in (self.plan, self.capture, self.replay):
            del doc["geometry"]["steps"][1]["attention"]["dispatch"]
        self.assertEqual(self.check()["field"], "steps[1].attention.dispatch")

    def test_independent_run_and_plan(self):
        self.replay["run"] = self.capture["run"]
        self.assertEqual(self.check()["field"], "$.run")
        self.replay["run"] = "second"
        for doc in (self.capture, self.replay):
            doc["geometry"]["steps"][0]["attention"]["mask"] = "other"
        self.assertEqual(self.check()["arm"], "capture")

    def test_worker_gather_disagrees_even_when_all_manifests_agree(self):
        for doc in (self.plan, self.capture, self.replay):
            doc["geometry"]["steps"][1]["logits_indices"].reverse()
        self.assertEqual(self.check()["field"], "steps[1].spans[0].sample")

    def test_field_specific_rejections(self):
        cases = [
            (("cohort", 1, "history", 0), 999, "cohort"),
            (("steps", 1, "active"), ["a"], "active"),
            (("steps", 1, "spans", 1, "rows"), [0], "rows"),
            (("steps", 1, "padded"), 4, "tokens"),
            (("steps", 1, "spans", 0, "start"), 0, "start"),
            (("steps", 1, "positions", 0), 2, "start"),
            (("steps", 1, "events", 1, "generation"), 0, "events"),
            (("steps", 1, "spans", 0, "sample"), [1, 0], "sample"),
            (("steps", 1, "visits", 1, "name"), "CORE1", "visits"),
            (("steps", 1, "spans", 0, "pages", "core", 0, "physical"), 1, "pages"),
            (("steps", 1, "spans", 0, "write_slots", "core", 0, "offset"), 3, "write_slots"),
            (("steps", 1, "spans", 1, "pages", "core", 0, "generation"), 0, "pages"),
            (("steps", 1, "spans", 0, "short_conv", "storage_offset"), 1, "storage_offset"),
            (("steps", 1, "layouts", "hidden", "stride", 0), 2, "stride"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=path):
                self.replay["geometry"] = deepcopy(self.plan["geometry"])
                parent = self.replay["geometry"]
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                result = self.check()
                self.assertEqual(result["status"], "UNMATCHED_GEOMETRY")
                self.assertIn(expected, result["field"])

    def test_truncated_replay(self):
        self.replay["geometry"]["steps"].pop()
        self.assertEqual(self.check()["field"], "geometry.steps")


if __name__ == "__main__":
    unittest.main()
