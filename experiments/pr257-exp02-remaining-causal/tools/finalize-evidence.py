"""Manifest and validate a compact evidence release. Never change a historical verdict."""

import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for n, stage in [(2, 36), (4, 127)]:
    case = root / f"tp{n}-sync-100-stage{stage}"
    val = json.loads((case / "causal-summary.json").read_text())
    assert any(x is not None for x in val["free_first_token_difference"])
    assert len(val["pairs"]) == 6
    assert all(p["entry_hashes_match"] for p in val["pairs"])
    assert len(val["replicas"]) == 3
    assert len(val["victim_recovery"]) == n
for f in root.rglob("*.csv"):
    data = f.read_bytes()
    if b"\r\n" in data:
        f.write_bytes(data.replace(b"\r\n", b"\n"))
files = sorted(
    p
    for p in root.rglob("*")
    if p.is_file()
    and p.name not in ("SHA256SUMS", "MANIFEST.json")
    and "__pycache__" not in p.parts
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


items = [
    dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=digest(p))
    for p in files
]
manifest = root / "MANIFEST.json"
manifest.write_text(
    json.dumps(
        dict(
            raw_root="nemo-server:/home/nemo/experiments/remaining.dmiFu3",
            historical="nemo-server:/home/nemo/experiments/pr257-final.ml6Bng",
            files=items,
        ),
        indent=2,
    )
    + "\n"
)
(root / "SHA256SUMS").write_text(
    "".join(f"{i['sha256']}  {i['path']}\n" for i in items)
    + f"{digest(manifest)}  MANIFEST.json\n"
)
