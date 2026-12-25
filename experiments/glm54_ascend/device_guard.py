"""Read-only guard shared by the 0B and M1 runners. Never contact the live service."""

from __future__ import annotations

import re
from pathlib import Path

from .native_smoke import CheckFailed

PROTECTED_PORT = 8078


def check_visible(visible: str) -> None:
    if not re.fullmatch(r"\d+(,\d+){7}", visible) or len(set(map(int, visible.split(",")))) != 8:
        raise CheckFailed("need_eight_distinct_visible_npus")


def check_idle(snapshot: dict, *, exclusive: bool, net: Path = Path("/proc/net")) -> None:
    """Require operator allocation *and* independent evidence before initializing Ascend."""
    if not exclusive:
        raise CheckFailed("exclusive_allocation_not_confirmed")
    try:
        for name in ("tcp", "tcp6"):
            path = net / name
            if name == "tcp6" and not path.exists():
                continue
            for row in path.read_text().splitlines()[1:]:
                fields = row.split()
                if fields[3] == "0A" and int(fields[1].split(":")[1], 16) == PROTECTED_PORT:
                    raise CheckFailed("protected_8078_listening")
    except (OSError, IndexError, ValueError) as exc:
        raise CheckFailed("cannot_check_listeners") from exc

    health = snapshot.get("model_health", [])
    hbm = snapshot.get("hbm_mib_used_total", [])
    if snapshot.get("exit") != 0 or len(health) != 8 or len(hbm) != 8:
        raise CheckFailed("incomplete_device_inventory")
    if any(name != "910B3" or state != "OK" for name, state in health):
        raise CheckFailed("expected_eight_healthy_910b3")
    # The diagnostic reserves 96% of each device. Reject occupied cards even when
    # a private container network namespace hides the production listener.
    if snapshot.get("processes_seen") or any(
        total < 64000 or used < 0 or used * 100 > total * 4 for used, total in hbm
    ):
        raise CheckFailed("npu_busy_or_insufficient_hbm")
