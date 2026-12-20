"""A one-shot CPU clock anchor for matching monotonic arrivals to nvidia-smi records."""

import argparse
import json
import time
from pathlib import Path


def sample():
    s = time.time_ns()
    m = time.monotonic_ns()
    t = time.time_ns()
    p = time.perf_counter_ns()
    return dict(
        wall_ns=(s + t) // 2,
        monotonic_ns=m,
        perf_counter_ns=p,
        width_ns=t - s,
        offset_ns=(s + t) // 2 - m,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", choices=["start", "end"])
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "metadata"
    directory.mkdir(exist_ok=True)
    val = min((sample() for _ in range(31)), key=lambda x: x["width_ns"])
    with (directory / f"clock-{args.point}.json").open("x") as f:
        json.dump(val, f)
