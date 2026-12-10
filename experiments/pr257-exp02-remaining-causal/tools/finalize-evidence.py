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
    assert all(
        not rank["different"] and rank["owners"] == 96
        for rank in val["victim_recovery"].values()
    )
    assert all(
        len(v["ids"]) == 3 and all(v["same"]) and v["all_output_hashes_present"]
        for v in val["replicas"].values()
    )
    inst = json.loads((case / "instrumentation-check.json").read_text())
    assert all(
        not a["differences"] and not a["returned_output_hash_unavailable"]
        for arm in inst.values()
        for a in arm.values()
    )
    tri = json.loads((case / "first-operator-triangle.json").read_text())
    assert len(tri) == n and all(
        a["input_equal_all_arms"]
        and a["maps_match"]
        and a["affected_values_match"]
        and a["upstream_small_matches"]
        and a["upstream_large_matches"]
        and a["large_padded"] == 0
        and a["small_large"] > 0
        for a in tri
    )
    assert (
        val["isolation"]["all_observed_forbidden_bytes"] == 0
        and val["isolation"]["padding_tail_slots"]
    )
    assert (
        val["historical_checkpoint"]["total"]
        and val["historical_checkpoint"]["matched"]
        == val["historical_checkpoint"]["total"]
    )
    if n == 4:
        post = json.loads((case / "victim-pos5-to8.json").read_text())
        assert len(post["history"]) == 16 and all(
            x["owners"] == 96 and not x["unequal"] for x in post["history"].values()
        )
        for i in range(n):
            results = json.loads((case / f"collective-{i}.json").read_text())
            actual = [v["vs_engine"] for v in results if "vs_engine" in v]
            assert len(actual) == 18 and all(v["neq"] == 0 for v in actual)
    else:
        replay = json.loads((case / "replay-blend.json").read_text())
        actual = [v["vs_model"] for v in replay if "vs_model" in v]
        assert len(actual) == 36 and all(
            v and all(x["neq"] == 0 for x in v.values()) for v in actual
        )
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
