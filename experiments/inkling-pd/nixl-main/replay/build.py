"""Recreate the historical launcher from content-checked tracked files.

No install, network access, GPU startup or modifications to the feature tree.
The five kit manifests intentionally omit unused raw ShareGPT text and the
standalone corpus selection utility. Serving uses frozen token IDs only.
"""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent


def add(archive, name, data):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(name)
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o700 if name.endswith(".sh") else 0o600
    archive.addfile(entry, io.BytesIO(data))


def build(src, out):
    out.mkdir(exist_ok=False, parents=True)
    launch = out / "launch"
    launch.mkdir()
    shutil.copytree(ROOT / "post", out / "post")
    for folder in ("tools", "validation"):
        shutil.copytree(ROOT / folder, out / folder)
    shutil.copyfile(ROOT / "qualified-run.sh", launch / "qualified-run.sh")
    archive_hashes = []
    code = {}
    for phase in ("w2", "one", "final", "diag", "life"):
        manifest = json.loads((ROOT / phase / "files.json").read_bytes())
        dest = launch / (phase + ".tgz")
        sums = []
        with (
            dest.open("xb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w|") as kit,
        ):
            for name, row in sorted(manifest.items()):
                entry = row["source"]
                if entry.startswith("git:"):
                    rev = entry.split(":", 1)[1]
                    if rev not in code:
                        raw = subprocess.check_output(
                            ["git", "-C", str(src), "archive", rev, "vllm_rlt"]
                        )
                        with tarfile.open(fileobj=io.BytesIO(raw)) as tree:
                            code[rev] = {
                                x.name: tree.extractfile(x).read()
                                for x in tree
                                if x.isfile()
                            }
                    data = code[rev][name]
                else:
                    path = ROOT / entry
                    if not path.resolve().is_relative_to(ROOT):
                        raise ValueError(path)
                    data = path.read_bytes()
                    if path.suffix == ".gz":
                        data = gzip.decompress(data)
                digest = hashlib.sha256(data).hexdigest()
                if digest != row["sha256"]:
                    raise ValueError(f"{phase} {name}: hash mismatch")
                sums.append(f"{digest}  {name}\n")
                add(kit, name, data)
            add(kit, "SHA256SUMS", "".join(sums).encode())
        archive_hashes.append(
            f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}\n"
        )
        print(phase, len(sums), "inputs verified")
    (launch / "KITS.sha256").write_text("".join(archive_hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="PR clone with full history"
    )
    p.add_argument("--out", type=Path, required=True, help="New, empty staging path")
    a = p.parse_args()
    build(a.source.resolve(), a.out.resolve())
