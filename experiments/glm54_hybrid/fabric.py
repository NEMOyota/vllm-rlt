"""Host-only A2 inventory and directed HCCN checks. Raw output stays on the host."""

from __future__ import annotations

import hashlib
import importlib.resources
import ipaddress
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CARDS = range(8)
TOOL = shutil.which("hccn_tool") or "/usr/local/Ascend/driver/tools/hccn_tool"


def query(*args):
    try:
        result = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=12,
            check=False,
        )
        return result.returncode, result.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, type(exc).__name__


def field(text, key):
    match = re.search(rf"(?im)^\s*(?:{key})[ \t]*[:=][ \t]*([^\r\n]+)", text)
    if match and match[1].strip().lower() not in {"-", "unknown", "n/a", "none", "null"}:
        return match[1].strip()
    return None


def address(value):
    try:
        ip = ipaddress.IPv4Address(value)
    except ValueError:
        return None
    if ip.is_unspecified or ip.is_loopback or ip.is_multicast or ip.is_reserved:
        return None
    return str(ip)


def parse_card(raw):
    def get(name):
        rc, text = raw[name]
        return text if rc == 0 else ""

    ip = field(get("ip"), r"(?:device\s+)?ip(?:v4)?[\s_]*(?:addr(?:ess)?)?|address")
    link = field(get("link"), r"link[\s_]+status")
    health = field(get("net_health"), r"net[\s_]+health(?:[\s_]+status)?")
    mtu = field(get("mtu"), "mtu")
    tls = field(get("tls"), r"(?:tls[\s_]+)?switch")
    neighbor = get("lldp")
    return dict(
        ip=address(ip.split()[0].split("/")[0]) if ip else None,
        link=link.upper() if link and link.upper() in ("UP", "DOWN") else None,
        health=health.upper()
        if health and health.upper() in ("SUCCESS", "FAIL", "FAILED")
        else None,
        mtu=int(mtu) if mtu and mtu.isdigit() else None,
        tls=tls.upper()
        if tls and tls.upper() in ("ON", "OFF", "ENABLE", "DISABLE", "0", "1")
        else None,
        chassis=field(neighbor, r"chassis[\s_-]*id|sys(?:tem)?[\s_-]*name"),
        port=field(neighbor, r"ifname|port[\s_-]*id|port[\s_-]*description"),
    )


def inventory(folder):
    """Do not assume HCCN tools are mounted inside Docker."""

    def card(index):
        return {
            name: query(TOOL, "-i", str(index), "-" + name, "-g")
            for name in ("ip", "link", "net_health", "mtu", "lldp", "tls")
        }

    with ThreadPoolExecutor(max_workers=len(CARDS)) as pool:
        raw = list(pool.map(card, CARDS))
    details = dict(cards=raw, topology=query("npu-smi", "info", "-t", "topo"))
    (folder / "fabric.local.json").write_text(json.dumps(details))
    cards = [parse_card(row) for row in raw]
    (folder / "cards.local.json").write_text(json.dumps(cards))
    return cards


def ping_result(rc, output):
    match = re.search(
        r"(\d+)\s+packets?\s+transmitted,\s*(\d+)\s+(?:packets?\s+)?received,"
        r"\s*([\d.]+)%\s+packet\s+loss",
        output,
        re.I,
    )
    if not match or not int(match[1]):
        return "?"
    sent, received = int(match[1]), int(match[2])
    if not received:
        return "-"
    if received < sent:
        return "~"
    return "+" if rc == 0 and sent == received and re.fullmatch(r"0+(\.0+)?", match[3]) else "?"


def matrix(folder, local, peer):
    # Only addresses reported by this job's peer. Never infer a subnet or use host ping.
    ips = [address(c["ip"]) for c in local + peer]

    def row(i):
        out = []
        for card in peer:
            target = address(card["ip"])
            if (folder / "STOP").exists() or not target or ips.count(target) != 1:
                out.append((None, "skipped"))
            else:
                out.append(query(TOOL, "-i", str(i), "-ping", "-g", "address", target))
        return out

    with ThreadPoolExecutor(max_workers=len(CARDS)) as pool:
        raw = list(pool.map(row, CARDS))
    (folder / "ping.local.json").write_text(json.dumps(raw))
    return ["".join(ping_result(*x) for x in row) for row in raw]


def summary(cards, peer, rank, rows):
    # Assign aliases in head-node order so both handoffs use the same labels.
    all_cards = peer + cards if rank else cards + peer
    ids = {}

    def alias(key, kind):
        if key is None:
            return None
        return ids.setdefault((kind, key), kind + str(len(ids)))

    public = []
    ips = [c["ip"] for c in all_cards]
    for c in all_cards:
        public.append(
            dict(
                link=c["link"],
                health=c["health"],
                mtu=c["mtu"],
                tls=c["tls"],
                ip="missing" if not c["ip"] else "duplicate" if ips.count(c["ip"]) > 1 else "set",
                neighbor=alias(c["chassis"], "n"),
                port=alias(c["port"], "p"),
            )
        )
    local = public[-8:] if rank else public[:8]
    return dict(
        cards=local,
        lldp_ports=sum(c["port"] is not None for c in local),
        ping_to_peer=rows,
        passed=sum(r.count("+") for r in rows),
        diagonal=sum(r[i] == "+" for i, r in enumerate(rows)),
    )


def prepare(folder):
    """Bind both nodes to the same probe sources, including for offline copies."""
    digest = hashlib.sha256()
    root = importlib.resources.files(__package__) if __package__ else Path(__file__).parent
    for name in ("host.py", "fabric.py", "npu_inventory.py", "node.py", "pd_probe.py", "link.py"):
        data = root.joinpath(name).read_bytes()
        digest.update(hashlib.sha256(data).digest())
        (folder / name).write_bytes(data)
    inventory(folder)
    return digest.hexdigest()


def report(folder, result, revision):
    rank = result["node"]

    def load(name, fallback):
        try:
            return json.loads((folder / name).read_text())
        except (OSError, ValueError):
            return fallback

    pd = load("pd.json", {"error": "NOT_COLLECTED"})
    ranks = [load(f"rank-{rank * 8 + i}.json", {}) for i in CARDS]
    cards = load("cards.local.json", [])
    peer = load("peer.local.json", [])
    rows = ["?" * 8] * 8
    if len(peer) == len(cards) == 8 and result["release"] == "PASS":
        print("P16_HCCN_MATRIX", flush=True)
        rows = matrix(folder, cards, peer)
    checks = {}
    for key in ("hccl", "gloo"):
        passed = [
            i for i, r in enumerate(ranks) if r.get("rank") == rank * 8 + i and r.get(key) == "PASS"
        ]
        checks[key] = dict(
            passed=len(passed), unverified=[rank * 8 + i for i in CARDS if i not in passed]
        )
    complete = all(x["passed"] == 8 for x in checks.values())
    ready = complete and not result["child_exit"] and result["release"] == "PASS"
    status = "PASS" if ready else "REVIEW"
    feedback = dict(
        **result,
        probe_sha256=revision,
        engine_loads=0,
        collectives=status,
        **checks,
        fabric=summary(cards, peer, rank, rows),
        pd=pd,
        pd_handoff="NOT_RUN",
        switch_topology="LOCAL_REVIEW",
    )
    (folder / "feedback.json").write_text(json.dumps(feedback, separators=(",", ":")) + "\n")
    print(f"COLLECTIVES={status} PING={feedback['fabric']['passed']}/64 PD_HANDOFF=NOT_RUN")
    return complete
