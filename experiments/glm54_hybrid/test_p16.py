"""P16 host contracts. Never contact real endpoints or load NPU modules here."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from . import fabric, host, node, p16, pd_probe


def test_standalone_probe(tmp_path):
    source = Path(__file__).resolve().parent
    archive = source.parents[1] / "P16.pyz"
    with ZipFile(archive) as package:
        for name in (
            "__init__",
            "p16",
            "host",
            "fabric",
            "npu_inventory",
            "node",
            "link",
            "pd_probe",
        ):
            assert package.read(f"glm54_hybrid/{name}.py") == (source / f"{name}.py").read_bytes()
    subprocess.run([sys.executable, "-I", str(archive), "--help"], cwd=tmp_path, check=True)


def raw_card(index):
    return {
        "ip": (0, f"ipaddr : 192.0.2.{index + 1}\nnetmask : 255.255.255.0"),
        "link": (0, "link status: UP"),
        "net_health": (0, "net health status : Success"),
        "mtu": (0, "mtu: 8192"),
        "tls": (0, "tls switch : on"),
        "lldp": (0, f"Chassis ID: PRIVATE-NAME\nIfname: PRIVATE-PORT{index}"),
    }


def cards(rank):
    return [fabric.parse_card(raw_card(8 * rank + i)) for i in range(8)]


@pytest.mark.parametrize(
    "rc,output,expected",
    [
        (0, "3 packets transmitted, 3 received, 0.00% packet loss", "+"),
        (0, "3 packets transmitted, 2 received, 33.33% packet loss", "~"),
        (1, "3 packets transmitted, 0 received, 100% packet loss", "-"),
        (0, "success", "?"),
        (1, "bad command", "?"),
        (None, "timeout", "?"),
    ],
)
def test_ping_requires_stats(rc, output, expected):
    assert fabric.ping_result(rc, output) == expected


def test_card_and_aliases():
    a, b = cards(0), cards(1)
    assert a[0] == dict(
        ip="192.0.2.1",
        link="UP",
        health="SUCCESS",
        mtu=8192,
        port="PRIVATE-PORT0",
        chassis="PRIVATE-NAME",
        tls="ON",
    )
    b[-1] = fabric.parse_card(
        dict(raw_card(15), ip=(1, "ipaddr: 192.0.2.12"), lldp=(0, "No neighbor"))
    )
    assert not b[-1]["ip"] and not b[-1]["port"]
    aliases = []
    for rank, (local, peer) in enumerate([(a, b), (b, a)]):
        result = fabric.summary(local, peer, rank, ["?" * 8] * 8)
        assert "PRIVATE" not in json.dumps(result) and "192.0" not in json.dumps(result)
        aliases.extend(result["cards"])
    assert aliases[0]["neighbor"] == aliases[8]["neighbor"]
    assert len({r["port"] for r in aliases[:-1]}) == 15
    assert aliases[-1]["ip"] == "missing"


def test_matrix_targets_only_reported_peer_cards(tmp_path, monkeypatch):
    a, b = cards(0), cards(1)
    b[0]["ip"] = a[0]["ip"]
    b[1]["ip"] = None
    b[2]["ip"] = "not an address"
    called = []

    def query(tool, flag, source, *args):
        assert flag == "-i" and args[:3] == ("-ping", "-g", "address")
        called.append((source, args[-1]))
        return 0, "3 packets transmitted, 3 received, 0% packet loss"

    monkeypatch.setattr(fabric, "query", query)
    assert fabric.matrix(tmp_path, a, b) == ["???+++++"] * 8
    assert sorted(called) == [(str(i), r["ip"]) for i in range(8) for r in b[3:]]


def test_local_mode_does_not_use_docker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["p16.py"])
    calls = []

    def query(*args):
        calls.append(args)
        return None, "unavailable"

    monkeypatch.setattr(fabric, "query", query)
    assert p16.main() == 0
    assert all(cmd[0] in (fabric.TOOL, "npu-smi") and "-ping" not in cmd for cmd in calls)
    assert len(list(tmp_path.glob("*/fabric.local.json"))) == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_launcher_stages_scripts_and_keeps_gaps(tmp_path, monkeypatch, rank):
    monkeypatch.setattr(host, "WORK", tmp_path)
    monkeypatch.setattr(host, "BASE", tmp_path)
    monkeypatch.setattr(host, "local_network", lambda nodes: (rank, "eth0"))
    monkeypatch.setattr(host, "preflight", lambda probe: ("cid", "image", [3456] * 8))
    monkeypatch.setattr(host, "devices", lambda: ([3456] * 8, None))
    monkeypatch.setattr(fabric, "query", lambda *args: (None, "missing"))

    def launch(cmd, stdout, stderr):
        folder = Path(stdout.name).parent
        assert cmd[-1] == "p16" and cmd[-2] == str(rank) and "smoke" not in cmd
        assert (folder / "node.py").is_file()
        assert (folder / "link.py").is_file()
        assert "OMP_NUM_THREADS=1" in cmd
        (folder / "peer.local.json").write_text(json.dumps(cards(1 - rank)))
        for i in range(rank * 8, rank * 8 + 8):
            (folder / f"rank-{i}.json").write_text(
                json.dumps(dict(rank=i, hccl="PASS", gloo="PASS"))
            )
        return 0

    monkeypatch.setattr(host.sp, "call", launch)
    assert host.run(["192.0.2.100", "192.0.2.101"], "p16") == 0
    feedback = next(tmp_path.glob("*/feedback.json"))
    data = json.loads(feedback.read_text())
    assert data["collectives"] == "PASS" and data["release"] == "PASS"
    assert data["pd_handoff"] == "NOT_RUN" and data["fabric"]["passed"] == 0
    assert data["engine_loads"] == 0 and "192.0.2" not in feedback.read_text()
    (feedback.parent / f"rank-{rank * 8}.json").write_text("{}")
    result = json.loads((feedback.parent / "host.json").read_text())
    assert not fabric.report(feedback.parent, result, "rev")
    assert json.loads(feedback.read_text())["hccl"]["unverified"] == [rank * 8]


def test_pd_query_never_constructs_connector_or_opens_model(tmp_path, monkeypatch):
    class Factory:
        @staticmethod
        def get_connector_class_by_name(name):
            if name == "MooncakeConnectorV2":
                return Factory
            raise ImportError("absent backend")

        def __init__(self):
            raise AssertionError

    resolved = pd_probe.resolve(Factory)
    assert resolved["MooncakeConnectorV2"]["implementation"].endswith(".Factory")
    assert resolved["NixlPullConnector"]["error"] == "ImportError"
    monkeypatch.setenv("PR3_IMAGE", "test")
    monkeypatch.setenv("PR3_SHA", "revision")
    assert json.loads(node.identity("p16", tmp_path))["mode"] == "p16"
