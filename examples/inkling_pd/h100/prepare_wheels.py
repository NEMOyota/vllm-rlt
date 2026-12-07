"""Stage the pinned Linux x86_64 wheels before provisioning H100 hardware."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from functools import partial
from pathlib import Path
from urllib.request import urlopen

VLLM_NAME = "vllm-0.35.0rc0-cp38-abi3-manylinux_2_28_x86_64.whl"
VLLM_PIN = "6b013f57739fd3d7d3d009921b5391b27825cc49"
NIXL_NAME = "nixl_cu13-1.5.2-cp312-cp312-manylinux_2_28_x86_64.whl"
VLLM_SHA = "58ecd923dca3295e1d672d908406f14503adfbabaff50eb3978d63d027929b73"
NIXL_SHA = "591eda3f14b72769590cd71b6b46fc5e483ef1b5a90a29a8ff464310c9cf6af2"


NIXL_WHEELS = [
    ("nixl-cu13", NIXL_NAME, NIXL_SHA),
    (
        "nixl",
        "nixl-1.5.2-py3-none-any.whl",
        "e4ef5e16f60be11622030e23333387bd73101102fc9f62efa1c99021d51550a6",
    ),
    (
        "nixl-cu12",
        "nixl_cu12-1.5.2-cp312-cp312-manylinux_2_28_x86_64.whl",
        "cf3ce43cb305730e4fbdb79d1c07a6648881e71e4aea61e51e7a7bfb852adae7",
    ),
]


def sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def stage(path, expected, source):
    if path.exists() and sha256(path) == expected:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with source() as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(tmp) != expected:
            raise RuntimeError(f"checksum mismatch for {path.name}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cached-vllm", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def vllm():
        if args.cached_vllm:
            return args.cached_vllm.open("rb")
        return urlopen(f"https://wheels.vllm.ai/{VLLM_PIN}/{VLLM_NAME}", timeout=180)

    def nixl(package, name):
        with urlopen(f"https://pypi.org/pypi/{package}/1.5.2/json", timeout=30) as r:
            asset = next(x for x in json.load(r)["urls"] if x["filename"] == name)
        return urlopen(asset["url"], timeout=180)

    stage(args.out / VLLM_NAME, VLLM_SHA, vllm)
    hashes = [f"{VLLM_SHA}  {VLLM_NAME}"]
    for package, name, digest in NIXL_WHEELS:
        stage(args.out / name, digest, partial(nixl, package, name))
        hashes.append(f"{digest}  {name}")
    (args.out / "SHA256SUMS").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    main()
