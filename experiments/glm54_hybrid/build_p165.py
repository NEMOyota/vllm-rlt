"""Build the weight-free Python zipapp from an explicit list of source files."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SOURCES = ("__init__", "fabric", "npu_inventory", "host", "p165", "p165_bench", "p165_node")


def build(target):
    source = Path(__file__).resolve().parent
    with ZipFile(target, "w") as z:
        for module in SOURCES:
            filename = f"{module}.py"
            z.writestr(
                ZipInfo(f"glm54_hybrid/{filename}"), (source / filename).read_bytes(), ZIP_DEFLATED
            )
        z.writestr(ZipInfo("__main__.py"), "from glm54_hybrid.p165 import cli\n\ncli()\n")


if __name__ == "__main__":
    build("P165.pyz")
