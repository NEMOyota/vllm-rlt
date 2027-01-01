"""Pack a pinned RLT tree and the two-node launcher, without model or run data."""

import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ("__init__", "host", "node", "link", "engine", "npu_inventory")
BOOT = b"""import sys
from pathlib import Path
from experiments.glm54_hybrid.host import cli
cli(Path(sys.argv[0]).resolve())
"""


def build(dest, *, harness=HARNESS, boot=BOOT):
    tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD:vllm_rlt"], cwd=ROOT, text=True
    ).strip()
    sources = subprocess.check_output(
        ["git", "ls-files", "vllm_rlt"], cwd=ROOT, text=True
    ).splitlines()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "vllm_rlt"], cwd=ROOT, check=True)
    files = ["pyproject.toml", "LICENSE", "NOTICE", "experiments/__init__.py", *sources]
    files.extend(f"experiments/glm54_hybrid/{name}.py" for name in harness)
    with ZipFile(dest, "w") as z:
        z.writestr(ZipInfo("__main__.py"), boot)
        z.writestr(ZipInfo("PRODUCT_TREE"), tree)
        for name in sorted(files):
            z.writestr(ZipInfo(name), (ROOT / name).read_bytes(), ZIP_DEFLATED)


if __name__ == "__main__":
    build("P17.pyz")
