"""Build the two-node snapshot from tracked product files and a small allow-list."""

from .build_p17 import HARNESS, build

MODULES = (*HARNESS, "workload", "snapshot", "observe", "traces", "export", "compare")
ENTRY = b"""import sys
from pathlib import Path
from experiments.glm54_hybrid.host import cli
from experiments.glm54_hybrid.compare import compare_cli
if sys.argv[1:2] == ["compare"]:
    raise SystemExit(compare_cli(sys.argv[2:]))
cli(Path(sys.argv[0]).resolve(), snapshot=True)
"""

if __name__ == "__main__":
    build("P18.pyz", harness=MODULES, boot=ENTRY)
