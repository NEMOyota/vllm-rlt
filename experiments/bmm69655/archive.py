"""Seal compact reports and inventory the larger raw evidence retained on the host."""

import hashlib
import json
import sys
from pathlib import Path


def digest(p):
    with p.open("rb") as f:
        value = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            value.update(chunk)
        return value.hexdigest()


root = Path(sys.argv[1])
dest = root / "reports"
raw = []
for group in ("out", "runs", "long/runs", "serving"):
    for p in sorted((root / group).rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        if "/__pycache__/" in str(p):
            continue
        raw.append(
            dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
        )
(dest / "RAW-INVENTORY.json").write_text(json.dumps(raw, indent=2) + "\n")
(dest / "MANIFEST.json").write_text(
    json.dumps(
        dict(
            raw_root=str(root),
            input_archive="/home/nemo/experiments/remaining.dmiFu3/TP2-RAW-FIRST-OPERATOR.tgz",
            input_archive_sha256="6f5600ed924798a453bcf52dc3fc77ea5878ba69ca12ff7ba1c3d767ae4d1d62",
            raw_files=len(raw),
            raw_bytes=sum(x["bytes"] for x in raw),
            base="8388958292cc0fad05e630ef9bfb8dc3550108a2",
            reports=sorted(
                p.name
                for p in dest.iterdir()
                if p.is_file() and p.name not in ("MANIFEST.json", "SHA256SUMS")
            ),
        ),
        indent=2,
    )
    + "\n"
)
(dest / "SHA256SUMS").write_text(
    "".join(
        f"{digest(p)}  {p.name}\n"
        for p in sorted(dest.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    )
)
