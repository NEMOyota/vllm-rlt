"""Linux CPU placement and optional Ascend telemetry for the W1 eight-card run."""

import json
import re
import shutil
import subprocess
import time
from pathlib import Path


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cpu_partitions(allowed, sys_cpu=Path("/sys/devices/system/cpu")):
    """Keep allowed SMT siblings together when at least eight cores are available."""
    cores = {}
    for cpu in sorted(allowed):
        siblings = read(sys_cpu / f"cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(siblings or f"cpu{cpu}", []).append(cpu)
    groups = list(cores.values())
    mode = (
        "physical_core_groups"
        if all(not str(k).startswith("cpu") for k in cores)
        else "logical_affinity"
    )
    if len(groups) < 8:
        groups = [[c] for c in sorted(allowed)]
        mode = "logical_affinity" if len(groups) >= 8 else "shared_cpu_sets"
    if len(groups) < 8:
        return mode, [groups[i % len(groups)] for i in range(8)]
    return mode, [
        [c for group in groups[i * len(groups) // 8 : (i + 1) * len(groups) // 8] for c in group]
        for i in range(8)
    ]


def cpu_cgroups():
    """Locate this process's CPU controller, also observe visible quota-bearing parents."""
    memberships = [
        line.split(":", 2) for line in (read(Path("/proc/self/cgroup")) or "").splitlines()
    ]
    for mount in (read(Path("/proc/self/mountinfo")) or "").splitlines():
        fields, fs = mount.split(" - ", 1)
        kind, _, options = fs.split()[:3]
        if kind not in {"cgroup", "cgroup2"}:
            continue
        root, point = map(Path, fields.split()[3:5])
        for _, ctl, member in memberships:
            if not (
                (kind == "cgroup2" and not ctl)
                or (kind == "cgroup" and "cpu" in ctl.split(",") and "cpu" in options.split(","))
            ):
                continue
            member = Path(member)
            # Some containers expose a namespaced membership relative to the mount.
            rel = (
                member.relative_to(root) if member.is_relative_to(root) else member.relative_to("/")
            )
            p = point / rel
            if ".." in rel.parts or not (p / "cpu.stat").is_file():
                continue
            levels = {}
            while p.is_relative_to(point):
                quota = read(p / "cpu.max") if kind == "cgroup2" else read(p / "cpu.cfs_quota_us")
                if not levels or (quota and quota.split()[0] not in ("max", "-1")):
                    levels[str(p)] = dict(
                        version=kind, quota=quota, period_us=read(p / "cpu.cfs_period_us")
                    )
                if p == point:
                    break
                p = p.parent
            return levels
    return {}


def cpu_stats(levels):
    values = {}
    for path in levels:
        raw = read(Path(path) / "cpu.stat")
        if raw is not None:
            stat = {k: int(v) for k, v in (line.split() for line in raw.splitlines())}
            if "throttled_time" in stat:  # cgroup v1 reports nanoseconds
                stat["throttled_usec"] = stat["throttled_time"] // 1000
            values[path] = stat
    return values


def smi(*args):
    start = time.time()
    try:
        p = subprocess.run(
            ["npu-smi", "info", *args], capture_output=True, text=True, errors="replace", timeout=4
        )
        return dict(
            ts=start,
            end=time.time(),
            args=args,
            code=p.returncode,
            output=(p.stdout + p.stderr).strip(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(ts=start, end=time.time(), args=args, code=None, output=str(exc))


def smi_devices(output):
    # npu-smi info -m: NPU ID, Chip ID, Chip Logic ID, Chip Name.
    devices = {}
    if not re.search(r"NPU\s+ID.*Chip\s+ID.*Chip\s+Logic\s+ID", output, re.I):
        return devices
    for line in output.splitlines():
        match = re.match(r"^\s*\|?\s*(\d+)\s+[|\s]*(\d+)\s+[|\s]*(\d+)\s+", line)
        if match:
            board, chip, logic = map(int, match.groups())
            devices[logic] = (board, chip)
    return devices


def sensor_values(output, metric):
    """Retain the driver's measurement labels and units (e.g. MHz versus W)."""
    values = {}
    for line in output.splitlines():
        label, sep, value = line.strip(" |").partition(":")
        if sep and metric in label.lower():
            number = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z°%]+)?\s*", value)
            if number:
                unit = " " + number[2] if number[2] else ""
                values[label.strip() + unit] = float(number[1])
    return values


def card_assignments(mapping):
    devices = smi_devices(mapping["output"]) if mapping["code"] == 0 else {}
    if not devices:
        return [dict(runtime_id=i, smi_board=None, smi_chip=None) for i in range(8)]
    cards = []
    for card in range(8):
        found = [(logic, chip) for logic, (board, chip) in devices.items() if board == card]
        if len(found) != 1:
            raise ValueError(
                f"npu-smi did not map board {card} to exactly one compute device: {devices}"
            )
        logic, chip = found[0]
        cards.append(dict(runtime_id=logic, smi_board=card, smi_chip=chip))
    return cards


def monitor(path, stop, mapping, cards):
    """Sample in the launcher; never execute management utilities in a timed worker."""
    with path.open("w", buffering=1) as f:

        def emit(**row):
            f.write(json.dumps(row) + "\n")

        if not shutil.which("npu-smi"):
            emit(status="unavailable", reason="npu-smi not in PATH")
            return
        emit(kind="mapping", cards=cards, **mapping)
        # Always keep the global table (it commonly exposes power and temperature).
        # Use board/chip IDs for per-device queries only when the mapping is known.
        unsupported = set()
        metrics = ("freq", "power", "temp")
        while not stop.is_set():
            emit(kind="inventory", **smi())
            for card, assignment in enumerate(cards):
                board, chip = assignment["smi_board"], assignment["smi_chip"]
                if board is None:
                    continue
                covered = set()
                for metric in ("common", *metrics):
                    if stop.is_set():
                        return
                    if metric in covered or (card, metric) in unsupported:
                        continue
                    args = ["-t", metric, "-i", str(board)]
                    if metric != "common":
                        args += ["-c", str(chip)]
                    sample = smi(*args)
                    readings = {}
                    for kind in metrics if metric == "common" else (metric,):
                        values = sensor_values(sample["output"], kind)
                        if values and sample["code"] == 0:
                            covered.add(kind)
                            readings.update(values)
                    emit(
                        kind=metric, card=card, board=board, chip=chip, readings=readings, **sample
                    )
                    if sample["code"] not in (0, None):
                        unsupported.add((card, metric))
            stop.wait(10)
