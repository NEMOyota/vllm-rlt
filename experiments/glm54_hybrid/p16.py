"""Weight-free probe. No arguments performs only local, read-only network queries."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Python 3.9 zipimport fills __package__ only after executing the module.
if "." in __name__:
    from . import fabric, host
else:
    import fabric
    import host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", nargs="*", metavar="HOST_IP")
    args = parser.parse_args()
    if len(args.nodes) not in (0, 2):
        parser.error("specify both host IPs in head/peer order or omit both")
    os.umask(0o077)
    if args.nodes:
        return host.main([*args.nodes, "p16"])
    folder = Path(tempfile.mkdtemp(prefix="p16.local.", dir=Path.cwd()))
    cards = fabric.inventory(folder)
    print(f"WORK={folder} MODE=LOCAL ENGINE_LOADS=0")
    print("Read fabric.local.json on site. Do not share host or switch identifiers.")
    for i, card in enumerate(cards):
        print(f"{i} link={card['link']} health={card['health']} lldp_port={bool(card['port'])}")
    return 0


def cli():
    try:
        status = main()
    except Exception as exc:
        print("BLOCKED", type(exc).__name__, str(exc))
        status = 1
    print(f"LAUNCHER_EXIT={status}")
    raise SystemExit(status)


if __name__ == "__main__":
    cli()
