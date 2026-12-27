"""Compare local A/B probes only where settings and generated work match."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .matrix import CONTROLS, engine_options


def _load(folder):
    return json.loads((folder / "feedback.json").read_text()), json.loads(
        (folder / "host.json").read_text()
    )


def compare(a, b, host_a, host_b):
    topic = a.get("topic")
    if topic != b.get("topic") or topic not in CONTROLS | {"decode"}:
        raise ValueError("Need a matched pair of a supported topic")
    if topic != "decode" and (not a.get("control") or b.get("control")):
        raise ValueError("Pass the disabled run first, then the enabled run")
    reasons = []
    for field in ("sha", "model_files"):
        if not a.get(field) or a.get(field) != b.get(field):
            reasons.append(field)
    if not host_a.get("image_config") or host_a.get("image_config") != host_b.get("image_config"):
        reasons.append("image_config")
    for data in (a, b):
        options = data["options"]
        sizes = options["compilation_config"]["decode_cudagraph_capture_request_sizes"]
        floor = options["additional_config"].get("rlt_ascend_kv_headroom_bytes", 0)
        if options != engine_options(
            topic, control=data["control"], sizes=sizes, headroom_mib=floor // 1024**2
        ):
            reasons.append("unplanned_settings")
        runtime = data.get("runtime") or {}
        if not data.get("evidence", {}).get("assembly") or runtime.get("sizes") != sizes:
            reasons.append("assembly")
    for key in (
        "kv_blocks",
        "kv_tokens",
        "kv_dtype",
        "utilization",
        "topology",
        "mode",
        "async_scheduling",
    ):
        first = (a.get("runtime") or {}).get(key)
        if first is None or first != (b.get("runtime") or {}).get(key):
            reasons.append(key)
    other = {row["name"]: row for row in b["rows"]}
    points = []
    for left in a["rows"]:
        right = other.get(left["name"], {})
        same = bool(
            left.get("input_sha256")
            and left["input_sha256"] == right.get("input_sha256")
            and left.get("output") == right.get("output")
            and left.get("requests") == right.get("requests")
            and all(
                r.get("output_tok_s") and not r.get("short") and not r.get("failures")
                for r in (left, right)
            )
        )

        def ratio(x, y):
            return round(x / y, 4) if same and not reasons and x and y else None

        points.append(
            dict(
                name=left["name"],
                same_work=same,
                same_output=left["output_sha256"] == right["output_sha256"] if same else None,
                throughput_ratio=ratio(right.get("output_tok_s"), left.get("output_tok_s")),
                ttft50_speedup=ratio(
                    left.get("ttft_ms", [None])[0], right.get("ttft_ms", [None])[0]
                ),
            )
        )
    return dict(scope="diagnostic", topic=topic, blocked_by=sorted(set(reasons)), rows=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("active", type=Path)
    args = parser.parse_args()
    a, host_a = _load(args.control)
    b, host_b = _load(args.active)
    print(json.dumps(compare(a, b, host_a, host_b), indent=2))


if __name__ == "__main__":
    main()
