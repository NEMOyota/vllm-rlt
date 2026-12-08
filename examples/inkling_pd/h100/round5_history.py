"""Recover client inputs and observed outputs without inferring historical GPU rows."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def recover(archive, history):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "241bf8ada265242f811c0f21a2ea59564f88ab684bca16cf4961b1ca078862a6":
        raise ValueError("expected the verified Round 4 dual-H100 archive")
    with tarfile.open(archive) as bundle:
        prefix = "plugin-retry.qy4BTJ/"
        driver = bundle.extractfile(prefix + "directed.py.run").read()
        if b"prompt = [(j*17+i*113)%10000+100 for j in range(128)]" not in driver:
            raise ValueError("unrecognized prompt generator")
        waves = {
            width: json.load(bundle.extractfile(prefix + f"natural/natural-c{width}.json"))
            for width in (1, 4, 8)
        }
    fixed = json.loads((history / "natural-source.json").read_bytes())
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [history / "natural-source.json", *sorted(history.glob("fixed-*.jsonl"))]
    }
    traces = {}
    for side in ("reference", "pd"):
        trace = {}
        for f in sorted(history.glob(f"fixed-{side}-*.jsonl")):
            for line in f.read_bytes().splitlines():
                row = json.loads(line)
                key = row["row"], row["position"]
                if key in trace or not (0 <= key[0] < 8 and 127 <= key[1] < 159):
                    raise ValueError("invalid or duplicate sampler observation")
                if row["forced"] != fixed[key[0]]["reference"][key[1] - 127]:
                    raise ValueError("wrong fixed-history token")
                trace[key] = row
        if len(trace) != 256:
            raise ValueError("incomplete historical fixed-history trace")
        traces[side] = trace
    for width, rows in waves.items():
        if [row["request"] for row in rows] != list(range(width)):
            raise ValueError("unexpected client-result ordering")
        for row in rows:
            if (
                len(row["reference"]) != 32
                or len(row["received"]) != 32
                or row["equal"] != (row["reference"] == row["received"])
            ):
                raise ValueError("incomplete or inconsistent natural result")
    attribution = {}
    for i in (1, 4):
        row = waves[8][i]
        first = next(
            j
            for j, (a, b) in enumerate(zip(row["reference"], row["received"], strict=True))
            if a != b
        )
        a, b = (traces[s] for s in ("reference", "pd"))
        pos = first + 127
        attribution[str(i)] = dict(
            index=first,
            position=pos,
            natural_tokens=[row["reference"][first], row["received"][first]],
            round3_fixed_hash_differences=sum(
                a[i, p]["sha"] != b[i, p]["sha"] for p in range(127, 159)
            ),
            round3_fixed_at_position=[a[i, pos], b[i, pos]],
        )
    return dict(
        archive_sha256=digest,
        driver_sha256=hashlib.sha256(driver).hexdigest(),
        prompt_source="driver-defined client input",
        prompts=[[(17 * j + 113 * i) % 10000 + 100 for j in range(128)] for i in range(8)],
        client_cohorts={str(w): list(range(w)) for w in waves},
        sampling=dict(
            max_tokens_total=32,
            prefill_tokens=1,
            decode_tokens=31,
            temperature=0,
            ignore_eos=True,
            stream=True,
            engine_seed=0,
        ),
        round4_natural=waves,
        round3_fixed_input_sha256=hashes,
        targets=attribution,
        missing_original=[
            "logical row to server request ID join",
            "actual HTTP arrival order",
            "per-target worker admission and physical rows",
            "ordered execution per layer and pass",
            "chunk boundaries and decode cohorts",
            "per-forward slot and block tables",
            "original per-target full logits and live tensors",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round4_archive", type=Path)
    parser.add_argument("round3_fixed_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(recover(args.round4_archive, args.round3_fixed_dir), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
