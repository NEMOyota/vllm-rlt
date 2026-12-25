"""Read-only guard shared by the 0B and M1 runners. Never contact the live service."""

from __future__ import annotations

import re
from pathlib import Path

from .native_smoke import CheckFailed
from .npu_inventory import DEVICE_COUNT, idle_error

PROTECTED_PORT = 8078


def check_visible(visible: str) -> None:
    if not re.fullmatch(r"\d+(,\d+)*", visible):
        raise CheckFailed("need_eight_distinct_visible_npus")
    devices = list(map(int, visible.split(",")))
    if len(devices) != DEVICE_COUNT or len(set(devices)) != DEVICE_COUNT:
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

    problem = idle_error(snapshot)
    if problem:
        raise CheckFailed(problem)
