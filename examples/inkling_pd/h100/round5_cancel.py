"""Rebuild cancellation sampling windows from the original decode worker events."""

import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path


def windows(rows):
    by_request = defaultdict(list)
    for event in rows:
        if event.get("role") == "decode" and event.get("rid"):
            by_request[event["rid"]].append(event)
    report = []
    for rid, events in by_request.items():

        def one(name, **filters):
            matches = [
                e
                for e in events
                if e["event"] == name and all(e.get(k) == v for k, v in filters.items())
            ]
            if len(matches) != 1:
                raise ValueError(f"{rid}: expected one {name} {filters}, found {len(matches)}")
            return matches[0]

        submit = one("submit")
        transfer = submit["transfer"]
        abort = one("finish_request", status="FINISHED_ABORTED")
        done = one("state", state="DONE", transfer=transfer)
        telemetry = one("telemetry", transfer=transfer)
        if (
            len({e["pid"] for e in events if e.get("transfer") == transfer}) != 1
            or telemetry["bytes"] <= 0
            or done["ns"] < submit["ns"]
        ):
            raise ValueError("inconsistent process, transfer time or byte count")
        samples = [
            e for e in events if e["event"] == "proc_after_close" and e["transfer"] == transfer
        ]
        if any(not submit["ns"] <= e["sample_start_ns"] <= e["ns"] <= done["ns"] for e in samples):
            raise ValueError("inconsistent PROC sampling interval")
        observed = any(e["sample_start_ns"] >= abort["ns"] for e in samples)
        report.append(
            dict(
                request=rid,
                transfer=transfer,
                bytes=telemetry["bytes"],
                abort_ns=abort["ns"],
                done_ns=done["ns"],
                after_close_samples=[[e["sample_start_ns"], e["ns"]] for e in samples],
                outcome="OVERLAP_OBSERVED" if observed else "NOT_EXERCISED",
            )
        )
    if not report:
        raise ValueError("no decode cancellation attempts")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--member", help="decode JSONL member of a tar archive")
    args = cli.parse_args()
    if args.member:
        with tarfile.open(args.source) as archive:
            stream = archive.extractfile(args.member)
            if stream is None:
                raise ValueError("missing decode event file")
            result = windows(map(json.loads, stream))
    else:
        with args.source.open() as stream:
            result = windows(map(json.loads, stream))
    print(json.dumps(result, indent=2))
