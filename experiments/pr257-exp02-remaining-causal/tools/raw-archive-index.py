"""Index the two downloadable operator archives, keeping them outside the small Git branch."""

import hashlib, json, sys, tarfile
from pathlib import Path

root, files = map(Path, sys.argv[1:])
out = []
for n in (2, 4):
    f = files / f"TP{n}-RAW-FIRST-OPERATOR.tgz"
    with tarfile.open(f, "r:gz") as t:
        members = [row.name for row in t if row.isfile()]
    assert len(members) == 5 * n
    with f.open("rb") as fp:
        dg = hashlib.file_digest(fp, "sha256").hexdigest()
    out.append(
        dict(
            file=f.name,
            size=f.stat().st_size,
            sha256=dg,
            members=members,
            server="nemo-server:/home/nemo/experiments/remaining.dmiFu3/" + f.name,
        )
    )
(root / "raw-archives.json").write_text(json.dumps(out, indent=2) + "\n")
