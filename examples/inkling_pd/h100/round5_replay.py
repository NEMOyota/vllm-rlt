"""Check an independent RLT replay against an intact capture of the same role."""

import json
from hashlib import file_digest


def verify_seal(folder):
    hashes = json.loads((folder / "checksums.json").read_bytes())
    files = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    if files != {*hashes, "checksums.json"}:
        raise ValueError("changed set of artifacts in sealed attempt")
    for key, value in hashes.items():
        with (folder / key).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != value:
                raise ValueError("changed attempt artifact: " + key)


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def signatures(records):
    relocated = {}
    output = []
    for step in records:
        rows = []
        for row in step["rows"]:
            groups = []
            for group in row["groups"]:
                pages = [
                    relocated.setdefault(b, len(relocated) + 1) if b else 0 for b in group["blocks"]
                ]
                # The worker verifies each nonnegative write against its raw block ID.
                slots = [s % group["block_size"] if s >= 0 else s for s in group["slots"]]
                groups.append(dict(width=group["block_size"], pages=pages, write_offsets=slots))
            rows.append(
                dict({k: v for k, v in row.items() if k not in ("rid", "groups")}, groups=groups)
            )
        output.append(dict({k: v for k, v in step.items() if k not in ("rows", "ns")}, rows=rows))
    return output


def compare_replay(ref, actual, roles):
    report = {}
    for role in roles:
        file = f"{role}-schedule.jsonl"
        expected, observed = (records(f / file) for f in (ref, actual))
        worker_file = f"round5-{role}/geometry.jsonl"
        left, right = (signatures(records(f / worker_file)) for f in (ref, actual))
        report[role] = dict(
            scheduler_steps=[len(expected), len(observed)],
            worker_steps=[len(left), len(right)],
            scheduler_match=bool(expected) and expected == observed,
            worker_match=bool(left) and left == right,
            first_worker_difference=next(
                (i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                min(len(left), len(right)) if len(left) != len(right) else None,
            ),
        )
    return dict(
        status="RLT_INPUTS_REPEAT"
        if all(v["scheduler_match"] and v["worker_match"] for v in report.values())
        else "UNMATCHED_GEOMETRY",
        roles=report,
    )
