"""CPU contracts for the P16.5 host, archive and timing math."""

import json
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from . import p165
from .build_p165 import build
from .p165_bench import LOCAL, MIB, WORLD, Point, plan, save, summarize


def test_archive(tmp_path):
    app = tmp_path / "P165.pyz"
    build(app)
    with ZipFile(app) as archive:
        assert archive.testzip() is None
        assert all(name.endswith(".py") for name in archive.namelist())
        assert b"glm54_hybrid.p165 import cli" in archive.read("__main__.py")
    subprocess.run([sys.executable, "-I", str(app), "--help"], check=True, cwd=tmp_path)
    other = tmp_path / "other.pyz"
    build(other)
    assert other.read_bytes() == app.read_bytes()


def test_plan():
    cases = list(plan())
    assert len(cases) == len({p.name for p in cases}) == 47
    assert all(c.nbytes % (2 * c.width) == 0 for c in cases)
    assert all(c.trials >= 100 for c in cases if c.nbytes <= 128 * 6144 * 2)
    assert {c.pairs for c in cases if c.op == "forward"} == {1, 8}
    assert {c.op for c in cases if c.scope == "intra8"} == {
        "all_reduce",
        "reduce_scatter",
        "all_gather",
        "all_to_all",
    }


def test_directional_bytes_and_time():
    p = Point("world16", "all_to_all", 16 * 65536, trials=3)
    assert p.cross_bytes == 4 * MIB
    times = [[10, 20, 10] for _ in range(WORLD)]
    times[13] = [11, 10, 40]
    result = summarize(p, 0, times, [])
    assert result["us_p50"] == 20
    assert result["us_p95"] == 40 and result["us_p99"] is None
    assert result["GB_s"] == round(4 * MIB / 20000, 3)
    assert "GB_s" not in summarize(p, 0, times, [1])
    assert Point("intra8", "all_to_all", 4096).cross_bytes is None
    assert Point("world16", "all_reduce", 4096).cross_bytes is None
    with pytest.raises(ValueError):
        summarize(p, 0, times[:-1], [])


def test_pair_direction_and_max_not_sum():
    p = Point("pair", "reverse", 32 * MIB, 8, repeats=4, trials=1)
    times = [[1000]] * 15 + [[2000]]
    row = summarize(p, 1, times, [])
    assert row["direction"] == "1->0" and row["GB_s"] == round(256 * MIB / 2e6, 3)
    assert Point("pair", "pingpong", 4096, 1).members(0) == [0]
    assert Point("pair", "forward", 4096, 1).members(1) == [0, 8]
    p = Point("intra8", "all_gather", 2048, trials=1)
    assert summarize(p, 0, times, [])["us_p50"] == 1000
    assert summarize(p, 1, times, [])["us_p50"] == 2000


def test_prefixes(monkeypatch):
    def query(tool, opt, index, key, operation):
        assert (opt, key, operation) == ("-i", "-ip", "-g")
        return 0, f"ipaddr: 192.0.2.{int(index) + 1}\nnetmask: 255.255.0.0"

    monkeypatch.setattr(p165.fabric, "query", query)
    verified = p165.npu_addresses(p165.prefix("192.0.2"))
    assert verified == {"matched": 8, "unique": 8, "missing": 0, "status": "PASS"}
    assert p165.npu_addresses("192.0.3")["status"] == "REVIEW"
    monkeypatch.setattr(p165.fabric, "query", lambda *args: (None, ""))
    assert p165.npu_addresses(None)["missing"] == 8
    with pytest.raises(ValueError):
        p165.prefix("123.45.300")


@pytest.mark.parametrize("node", [0, 1])
def test_reports_and_late_exit(node, tmp_path):
    rows = [summarize(c, node, [[31] * c.trials] * WORLD, []) for c in plan()]
    save(tmp_path / "results.json", rows)
    for rank in range(node * LOCAL, (node + 1) * LOCAL):
        save(
            tmp_path / f"rank-{rank}.json", dict(phase="destroyed", points=len(rows), complete=True)
        )

    def report(code):
        return p165.report(tmp_path, node, "abc", code, [3400] * 8, [3401] * 8, None)

    save(tmp_path / "children.json", dict(exit=[0] * 8))
    good = report(0)
    assert good["measurements"] == "COLLECTED" and good["teardown"] == "PASS"
    save(tmp_path / "children.json", dict(exit=[0] * 7 + [-15], reason="teardown_timeout"))
    late = report(1)
    assert late["measurements"] == "COLLECTED" and late["teardown"] == "REVIEW"
    assert late["child_exit"] == 1 and late["release"] == "PASS"
    assert (tmp_path / "feedback.json").stat().st_size < 30000
    rows[4]["bad_ranks"] = [2]
    save(tmp_path / "results.json", rows)
    assert report(0)["measurements"] == "REVIEW"
    save(tmp_path / "results.json", rows[:-1])
    assert report(1)["measurements"] == "INCOMPLETE"


def test_host_command_no_model(tmp_path, monkeypatch):
    host = p165.host
    monkeypatch.setattr(host, "BASE", tmp_path)
    monkeypatch.setattr(host, "WORK", tmp_path)
    monkeypatch.setattr(host, "local_network", lambda nodes: (1, "host_if"))
    monkeypatch.setattr(host, "preflight", lambda probe_only: ("testing", "image", [3400] * LOCAL))
    monkeypatch.setattr(host, "devices", lambda: ([3400] * LOCAL, None))
    monkeypatch.setattr(p165.fabric, "query", lambda *args: (1, ""))
    with patch.object(p165.subprocess, "Popen") as popen:
        popen.return_value.wait.return_value = 1
        assert p165.run(["192.0.2.11", "192.0.2.12"], ["192.0.2", "192.0.3"]) == 1
        cmd = popen.call_args.args[0]
        assert cmd[-6:] == ["testing", "python3", "-B", "p165_node.py", "192.0.2.11", "1"]
        assert "HCCL_IF_IP=192.0.2.12" in cmd and "HCCL_SOCKET_IFNAME=host_if" in cmd
    f = next(tmp_path.glob("*/feedback.json"))
    assert "192.0." not in f.read_text()
    assert json.loads(f.read_text())["npu_addresses"]["missing"] == 8
    assert not (f.parent / "engine.py").exists()
