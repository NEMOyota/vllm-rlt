"""Wait for qualified services to release their loopback ports and retain owner evidence."""

import json
import socket
import subprocess
import time
from pathlib import Path


def service_ports(port, arm):
    ports = [port] if arm == "A" else [port, port + 1]
    if arm in ("D", "E"):
        ports += [port + 100, port + 101]
    return ports


def record(log, ports, phase, case, blocked=None):
    query = "( " + " or ".join(f"sport = :{p}" for p in ports) + " )"
    sockets = subprocess.run(["ss", "-Hantp", query], capture_output=True, text=True, check=True)
    with Path(log).open("a") as f:
        print(
            json.dumps(
                dict(
                    utc=time.time(),
                    case=str(case),
                    phase=phase,
                    ports=ports,
                    blocked=blocked,
                    sockets=sockets.stdout.splitlines(),
                )
            ),
            file=f,
        )


def wait_free(log, port, arm, phase, case):
    ports = service_ports(port, arm)
    deadline = time.monotonic() + 130
    old = None
    while True:
        blocked = []
        for p in ports:
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", p))
                except OSError:
                    blocked.append(p)
        if blocked != old:
            record(log, ports, phase, case, blocked)
            old = blocked
        if not blocked:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"ports still unavailable after teardown or before launch: {blocked}"
            )
        time.sleep(1)
