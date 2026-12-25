"""Shared host and container checks for the GLM-5.4 eight-card diagnostic.

Only the standard library is available on the host. The CLI consumes the stdout
of a successful `npu-smi info` and returns a summary without PIDs or addresses.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

DEVICE_COUNT = 8
# Calibrated for 64 GiB 910B3 cards. Exclusive, process-free samples on HDK
# 26.2.rc1 ranged from 3441 to 3504 MiB. Never learn a limit from the job
# we are about to admit, even if its usage is stable across samples.
HBM_CAPACITY_MIB = 64 * 1024
IDLE_HIGH_WATER_MIB = 3504
IDLE_MARGIN_MIB = 256
IDLE_LIMIT_MIB = IDLE_HIGH_WATER_MIB + IDLE_MARGIN_MIB


def _processes_seen(text: str, device_ids: set[int]) -> bool | None:
    # A PID takes precedence over idle markers from other devices. Some
    # versions omit the header when no processes are running.
    if re.search(r"\|\s*\d+(?:\s+\d+)?\s*\|\s*\d+\s*\|", text):
        return True
    idle = re.findall(
        r"\bno running processes(?: found)?(?: in NPU\s+(\d+))?\.?\s*(?:\||$)",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if "" in idle or (idle and set(map(int, idle)) == device_ids):
        return False
    # Missing or partially reported tables cannot establish idleness.
    return None


def parse_inventory(text: str, returncode: int) -> dict[str, Any]:
    sections = re.split(r"\bProcess\s+id\b", text, maxsplit=1, flags=re.IGNORECASE)
    board = sections[0]
    devices = re.findall(r"\|\s*(\d+)\s+(9\d\d[A-Z]\d*)\s*\|\s*(\w+)", board)
    device_ids = {int(index) for index, _, _ in devices}
    hbm = re.findall(r"[\s|](-?\d+)\s*/\s*(\d{5,6})\s*\|\s*$", board, re.MULTILINE)
    return {
        "exit": returncode,
        "model_health": [(name, state) for _, name, state in devices],
        "distinct_devices": len(device_ids),
        "processes_seen": _processes_seen(sections[-1], device_ids),
        "hbm_mib_used_total": [[int(u), int(t)] for u, t in hbm] if "HBM-Usage" in board else [],
        "idle_limit_mib": IDLE_LIMIT_MIB,
    }


def idle_error(snapshot: dict) -> str | None:
    """Check every device independently, including when the PID namespace is private."""
    health = snapshot.get("model_health", [])
    hbm = snapshot.get("hbm_mib_used_total", [])
    if (
        snapshot.get("exit") != 0
        or len(health) != DEVICE_COUNT
        or snapshot.get("distinct_devices", len(health)) != DEVICE_COUNT
        or len(hbm) != DEVICE_COUNT
    ):
        return "incomplete_device_inventory"
    if any(name != "910B3" or state != "OK" for name, state in health):
        return "expected_eight_healthy_910b3"
    if snapshot.get("processes_seen") is True:
        return "npu_busy_processes"
    if snapshot.get("processes_seen") is not False:
        return "unknown_npu_processes"
    for used, total in hbm:
        if total != HBM_CAPACITY_MIB:
            return "unexpected_910b3_hbm_capacity"
        if not 0 <= used <= total:
            return "invalid_hbm_reading"
        if used > IDLE_LIMIT_MIB:
            return "npu_busy_above_idle_baseline"
    return None


if __name__ == "__main__":
    inventory = parse_inventory(sys.stdin.read(), 0)
    print(json.dumps(dict(inventory, idle_error=idle_error(inventory))))
