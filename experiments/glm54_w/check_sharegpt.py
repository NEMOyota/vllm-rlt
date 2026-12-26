"""Validate a local ShareGPT JSON without loading a model or printing any text."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_sharegpt(path: Path, expected_sha256: str) -> list[dict]:
    """Verify the original bytes and preserve the supplied order and roles."""
    path = path.resolve(strict=True)
    if Path(__file__).resolve().parents[2] in path.parents:
        raise ValueError("keep the private dataset outside the checkout")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("ShareGPT SHA-256 mismatch")

    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a non-empty ShareGPT array")
    for index, row in enumerate(rows):
        turns = row.get("conversations") if isinstance(row, dict) else None
        if (
            not isinstance(turns, list)
            or len(turns) < 2
            or not all(
                isinstance(turn, dict)
                and turn.get("from") in ("human", "gpt")
                and isinstance(turn.get("value"), str)
                and turn["value"].strip()
                for turn in turns
            )
        ):
            raise ValueError(f"invalid conversation at index {index}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True, help="SHA-256 of the original JSON")
    args = parser.parse_args()
    try:
        rows = read_sharegpt(args.path, args.sha256)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ShareGPT verification failed: {exc}\n")
    roles = Counter(row["conversations"][0]["from"] for row in rows)
    print(
        json.dumps(
            dict(status="PASS", rows=len(rows), first_role=roles, sha256=args.sha256.lower())
        )
    )


if __name__ == "__main__":
    main()
