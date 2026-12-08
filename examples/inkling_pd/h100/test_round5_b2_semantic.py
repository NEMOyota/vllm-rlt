"""B2 CPU replay. Set ROUND5_B2_ARCHIVE to run the original H100 evidence tests."""

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from round5_b2_semantic import ARCHIVE_SHA256, project_step, review, semantic_result, verdict
from round5_native import analyze


class ProvenanceTests(unittest.TestCase):
    def test_projection_keeps_other_words_and_rejects_an_observed_read(self):
        visits = (
            [(i, 0) for i in range(6)]
            + [(i, p) for p in range(3) for i in range(6, 18)]
            + [(i, 0) for i in range(18, 24)]
        )
        metadata = dict(shape=[9], dtype="int32", values=list(range(9)))
        plan = dict(
            type="vllm.models.inkling2.nvidia.attention.Inkling2AttentionMetadata",
            fields=dict(
                num_actual_tokens=1,
                num_decode_tokens=1,
                max_query_len=1,
                num_prefill_tokens=0,
                causal=True,
                seq_lens=dict(values=[159]),
                scheduler_metadata=metadata,
            ),
        )
        step = dict(
            index=34,
            order=[6],
            actual=1,
            padded=1,
            attention=dict(plans=[plan]),
            visits=[dict(layer=i, pass_index=p) for i, p in visits],
            attention_consumers=[
                dict(event="kernel", kernel="rel_decode_attention", visit=[i, p]) for i, p in visits
            ],
        )
        project_step(step, step)
        self.assertEqual(metadata["values"], [0, 1, 0, 3, 4, 5, 0, 7, 8])
        step["attention_consumers"].append(dict(event="read", visit=[23, 0]))
        self.assertEqual(verdict(lambda: project_step(step, step))["status"], "BLOCKED")

    def test_unknown_archive_blocked_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown.tgz"
            path.write_bytes(b"unknown evidence")
            self.assertEqual(verdict(lambda: review(path))["status"], "BLOCKED")


@unittest.skipUnless(os.environ.get("ROUND5_B2_ARCHIVE"), "requires the historical H100 archive")
class ArchivedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        archive = Path(os.environ["ROUND5_B2_ARCHIVE"])
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
                raise ValueError("unexpected test archive")
        with tarfile.open(archive) as bundle:
            bundle.extractall(cls.temp.name, filter="data")
        (cls.reference,) = Path(cls.temp.name).glob("*/round5-native-*")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / self.reference.name
        shutil.copytree(self.reference, self.folder)
        shutil.copy(self.reference.parent / "commit.txt", self.folder.parent)
        self.trace = self.folder / "worker.jsonl"
        self.records = [json.loads(line) for line in self.trace.read_text().splitlines()]
        self.step = next(r for r in self.records if (r["wave"], r["index"]) == ("chunkrep1", 34))
        self.meta = self.step["attention"]["plans"][0]["fields"]["scheduler_metadata"]

    def write_trace(self):
        self.trace.write_text("".join(json.dumps(r) + "\n" for r in self.records))

    def check(self):
        return verdict(lambda: semantic_result(self.folder, self.reference))

    def test_padding_only_strict_and_semantic_verdicts(self):
        for i in (2, 6):
            self.meta["values"][i] ^= 123
        self.write_trace()
        self.assertEqual(
            list(analyze(self.folder)["replays_match_recorded_inputs"].values()), [False] * 3
        )
        self.assertEqual(list(self.check()["replays_match_recorded_inputs"].values()), [True] * 3)

    def test_each_unmasked_word_rejects_replay_including_semaphore(self):
        for index in (0, 1, 3, 4, 5, 7, 8):
            with self.subTest(index=index):
                self.meta["values"][index] ^= 1
                self.write_trace()
                result = self.check()
                self.assertEqual(result["status"], "UNMATCHED_GEOMETRY")
                self.assertEqual(
                    result["step_differences"]["chunkrep1"], [{"step": 34, "fields": ["attention"]}]
                )
                self.meta["values"][index] ^= 1

    def test_slot_change_rejected(self):
        self.step["slots"] = [2]
        self.write_trace()
        self.assertEqual(
            self.check()["step_differences"]["chunkrep1"], [{"step": 34, "fields": ["slots"]}]
        )

    def test_real_block_and_write_edits_rejected(self):
        path = self.folder / self.step["tables"]
        with np.load(path) as tables:
            arrays = dict(tables)
        # At position 158 group 0 uses 16-token pages; test both the
        # addressed page and an inactive tail entry in the original table.
        for name, index in (("group0", 158 // 16), ("group0", -1), ("writes", 0)):
            with self.subTest(name=name, index=index):
                arrays[name].flat[index] ^= 1
                np.savez_compressed(path, **arrays)
                self.assertEqual(self.check()["status"], "UNMATCHED_GEOMETRY")
                arrays[name].flat[index] ^= 1

    def test_same_index_in_other_plan_or_step_remains_strict(self):
        for index, plan_id in ((34, 2), (33, 0)):
            with self.subTest(index=index, plan_id=plan_id):
                step = next(
                    r for r in self.records if (r["wave"], r["index"]) == ("chunkrep1", index)
                )
                words = step["attention"]["plans"][plan_id]["fields"]["scheduler_metadata"][
                    "values"
                ]
                words[2] ^= 1
                self.write_trace()
                self.assertEqual(self.check()["status"], "UNMATCHED_GEOMETRY")
                words[2] ^= 1

    def test_unrecognized_shapes_and_missing_evidence_blocked(self):
        self.meta["shape"] = [3, 3]
        self.write_trace()
        self.assertEqual(self.check()["status"], "BLOCKED")
        self.meta["shape"] = [9]
        del self.meta["dtype"]
        self.write_trace()
        self.assertEqual(self.check()["status"], "BLOCKED")

    def test_unrecognized_consumer_blocked(self):
        self.step["attention_consumers"][0]["kernel"] = "rel_attention"
        self.write_trace()
        self.assertEqual(self.check()["status"], "BLOCKED")

    def test_unknown_build_and_collector_blocked(self):
        path = self.folder / "identity.json"
        identity = json.loads(path.read_bytes())
        identity["torch"] = "new-version"
        path.write_text(json.dumps(identity))
        self.assertEqual(self.check()["status"], "BLOCKED")
        shutil.copy(self.reference / path.name, path)
        (self.folder.parent / "commit.txt").write_text("unknown")
        self.assertEqual(self.check()["status"], "BLOCKED")
