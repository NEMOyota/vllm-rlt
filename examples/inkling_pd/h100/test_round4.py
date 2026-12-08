import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from qualification_cases import Unobserved
from round4_capture import locate, slice_inputs
from round4_evidence import analyze, logit_metrics
from round4_matrix import compare_matched
from round4_registration import verify


class TestRound4(unittest.TestCase):
    def test_matched_wave_requires_geometry_and_full_logit_equality(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for label in ("reference", "pd"):
                arm = path / "round4-capture" / (label + "-prefill")
                arm.mkdir(parents=True)
                order = [f"{label}-qualhist{i}end" for i in range(8)]
                samples = [
                    dict(
                        row=i,
                        position=127,
                        index=i,
                        order=order,
                        padded=8,
                        tokens=8,
                        dtype="torch.float32",
                        logits_indices=list(range(8)),
                        token_ids=list(range(8)),
                        positions=[127] * 8,
                        seq_counts=[1] * 8,
                    )
                    for i in range(8)
                ]
                groups = [
                    dict(op=op, spans=[dict(request=order[7], depth=depth)])
                    for op, depth in (
                        ("PRELUDE", 0),
                        ("CORE", 0),
                        ("CORE", 1),
                        ("CORE", 2),
                        ("CODA", 3),
                    )
                ]
                for filename, rows in (("groups", groups), ("geometry", samples)):
                    (arm / (filename + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))
                for i in range(8):
                    np.save(arm / f"logits-{i}-127.npy", np.array([1.0, 2.0], dtype="f4"))
            self.assertEqual(compare_matched(path, 7)["status"], "PASS")
            np.save(arm / "logits-2-127.npy", np.array([1.0, 3.0], dtype="f4"))
            self.assertEqual(compare_matched(path, 7)["status"], "FAIL")
            samples[2]["padded"] += 1
            (arm / "geometry.jsonl").write_text("\n".join(map(json.dumps, samples)))
            self.assertEqual(compare_matched(path, 7)["status"], "BLOCKED")

    def test_registration_observation_requires_real_change(self):
        def record(epoch, checksum, seen):
            return dict(
                engine="P",
                generation=epoch,
                snapshots=[
                    dict(registration_sha=checksum),
                    dict(reported_epochs={"P": seen}, peers={"P": 1}),
                ],
            )

        before = record(1, "x", 1)
        verify(before, record(2, "y", 2))
        with self.assertRaises(Unobserved):
            verify(before, record(2, "x", 2))
        with self.assertRaises(AssertionError):
            verify(before, record(2, "y", 1))

    def test_deterministic_projection_replay(self):
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        weight = torch.eye(4)
        a, b, c = slice_inputs([x, x, x], 2)
        self.assertIs(a, b)
        self.assertIs(a, c)
        full = torch.nn.functional.linear(x, weight)[2]
        row = torch.nn.functional.linear(a, weight)[0]
        self.assertTrue(logit_metrics(full.numpy(), row.numpy())["fp32_bitwise_equal"])
        spans = [
            SimpleNamespace(request_id="a", token_start=126, token_end=128, token_count=2),
            SimpleNamespace(request_id="b", token_start=126, token_end=128, token_count=2),
        ]
        self.assertEqual(locate(spans, "b", 127, 4), 3)
        self.assertIsNone(locate(spans, "b", 127, 5))

    def test_error_with_unchanged_greedy_token(self):
        a = np.array([8, 7, -2], dtype=np.float32)
        b = np.array([8, 7.125, -2], dtype=np.float32)
        m = logit_metrics(a, b)
        self.assertFalse(m["rounded_bf16_bitwise_equal"])
        self.assertEqual(m["max_abs"], 0.125)
        self.assertEqual(m["reference"]["tokens"], m["pd"]["tokens"])
        self.assertEqual(m["pd"]["margin"], 0.875)
        with self.assertRaises(ValueError):
            logit_metrics(a, b[:2])

    def test_fixed_history_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ids = list(range(32))
            (p / "natural-source.json").write_text(
                json.dumps([dict(request=0, reference=ids, received=ids, equal=True)])
            )
            for side in ("reference", "pd"):
                rid = "qualhist0end-" + side
                with (p / f"fixed-{side}-prefill.jsonl").open("w") as f:
                    for i in ids:
                        print(
                            json.dumps(
                                dict(
                                    row=0,
                                    position=i + 127,
                                    sha="x",
                                    forced=i,
                                    sampled=i,
                                    rid=rid,
                                    batch=[rid],
                                    physical=1,
                                )
                            ),
                            file=f,
                        )
            self.assertEqual(analyze(p)["counts"]["same_sampler_geometry"], 32)
            (p / "fixed-pd-prefill.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                analyze(p)
