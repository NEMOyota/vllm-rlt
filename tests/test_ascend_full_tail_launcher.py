import csv
import json
import subprocess
import sys
from pathlib import Path
from threading import Barrier

import pytest

from benchmarks import ascend_full_tail as bench


@pytest.mark.parametrize("fail_first,primer_cost", [(False, False), (True, False), (False, True)])
def test_two_rounds_overlap_and_keep_each_pair_on_its_card(
    tmp_path, monkeypatch, fail_first, primer_cost
):
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["launcher", "--checkpoint", str(tmp_path), "--out", str(out)])
    if primer_cost:
        sys.argv.append("--primer-cost")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(bench, "fingerprint", lambda path: {})
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "rev")
    rendezvous = Barrier(2)
    order = {"0": [], "1": []}

    def run(argv, *, env, stdout, stderr):
        card = env["ASCEND_RT_VISIBLE_DEVICES"]
        arm = argv[argv.index("--arm") + 1]
        if not order[card]:
            rendezvous.wait(timeout=5)
        order[card].append(arm)
        assert ("--primer-cost" in argv) == primer_cost
        if fail_first and card == "0":
            return subprocess.CompletedProcess(argv, 9)
        row = dict(
            arm=arm,
            physical_card=card,
            target={"tokens": [[10]]},
            stages={"primer": {"tokens": [[11]]}},
            inputs={},
            config={},
            issues=[],
            metrics={"ttft_ms": 2 if arm == "A" else 1},
        )
        if primer_cost:
            length = bench.WORK.length if arm == "A" else bench.WORK.prefix
            row.update(
                experiment="primer-cost",
                primer_prefill_rows=length,
                primer_chunks=length // 256,
                published_pages=length // 16,
                hit_tokens=3072,
                target_prefill_rows=1024,
                target_chunks=4,
                checks={"drained": True},
            )
            row["target"]["fia_calls"] = 384
            row["stages"]["primer"]["hit_tokens"] = 0
            row["inputs"] = dict(
                primer_tokens=length,
                primer_sha256="donor" if arm == "A" else "shared",
                donor_sha256="donor",
                shared_sha256="shared",
            )
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps(row))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(bench.subprocess, "run", run)
    if fail_first:
        with pytest.raises(SystemExit, match="round-1-A"):
            bench.main()
    else:
        bench.main()
    report = json.loads((out / "summary.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["round_cards"] == ["0", "1"]
    assert order == {"0": ["A"] if fail_first else ["A", "B"], "1": ["B", "A"]}
    for cmd in manifest["commands"]:
        assert cmd["physical_card"] == str(cmd["round"] - 1)
        assert cmd["end_utc"] >= cmd["start_utc"]
    assert [(p["order"], p["physical_card"]) for p in report["pairs"]] == (
        [("BA", "1")] if fail_first else [("AB", "0"), ("BA", "1")]
    )
    assert report["status"] == ("INCOMPLETE" if fail_first else "PASS")
    if primer_cost:
        with (out / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [(r["arm"], r["primer_rows"]) for r in rows] == [
            ("A", "4096"),
            ("B", "3072"),
            ("B", "3072"),
            ("A", "4096"),
        ]
        assert all(r["target_fia_calls"] == "384" for r in rows)
