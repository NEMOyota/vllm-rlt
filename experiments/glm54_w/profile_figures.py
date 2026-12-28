"""Sanitized, reproducible SVGs from a #315 pair summary or a timeline digest."""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
from pathlib import Path
from statistics import median

ARMS = ("native_tp8", "rlt_tp8")
NAMES = ("Native", "RLT")
INK = "#132D42"
MUTED = "#465F72"
GRID = "#DCE6EC"
NATIVE = "#285BBD"
RLT = "#007965"
COLORS = (NATIVE, RLT)
LIGHT = ("#96B6EF", "#75CCB6")
WARM = "#AD4516"
W = 1240


class Figure:
    def __init__(self, height, title, subtitle, sha):
        self.source = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
            f'width="{W}" height="{height}" font-family="Liberation Sans, Arial, sans-serif">',
            f"<title>{html.escape(title)}</title>",
        ]
        self.rect(0, 0, W, height, "white")
        self.rect(0, 0, W, 6, RLT)
        self.label(
            44,
            41,
            "GLM-5.4   /   ASCEND 910B3     •     TP8 + EP8    /    DP1     •     W4A8",
            16,
            RLT,
            700,
        )
        self.label(W - 44, 41, "#315     /     " + sha[:7], 16, MUTED, 700, "end")
        self.label(42, 90, title, 36, INK, 700)
        self.label(44, 124, subtitle, 19, MUTED)

    def rect(self, x, y, w, h, fill):
        if w > 0 and h > 0:
            self.source.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>'
            )

    def label(self, x, y, value, size=17, color=INK, weight=400, anchor="start"):
        self.source.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>'
        )

    def save(self, path):
        path.write_text("\n".join(self.source + ["</svg>"]) + "\n", encoding="utf-8")


def check_pair(data):
    jobs = data["jobs"]
    if (
        data["mode"] != "pair"
        or data["profile_rank"] != 0
        or data["status"] != "EXPORTED"
        or data.get("warnings")
        or not re.fullmatch("[0-9a-f]{40}", data["product"])
    ):
        raise ValueError("Expected an exported, rank-zero profile pair")
    a, b = [jobs[arm]["run"] for arm in ARMS]
    if (
        not a["inputs_sha256"]
        or a["inputs_sha256"] != b["inputs_sha256"]
        or a["runtime"] != b["runtime"]
    ):
        raise ValueError("Unmatched inputs or runtime")
    if a["runtime"]["topology"] != [8, 8, 1]:
        raise ValueError("Expected TP8 + EP8, DP1")
    for arm in ARMS:
        job = jobs[arm]
        if job["exit"] != 0 or job["run"]["status"] != "FINISHED" or job["run"]["warnings"]:
            raise ValueError("Incomplete arm")
        for name, width in (("W1", 128), ("W3", 4096)):
            for mode in ("ops", "full"):
                key = name + "_" + mode
                step = job["run"]["captures"][key]
                part = job["exports"][key]
                if (
                    part["status"] != "EXPORTED"
                    or part["gaps"]
                    or (step["input"], step["output"], step["finish"], step["preemptions"])
                    != (width, 128, "length", 0)
                    or any(
                        part["flags"][flag] != (mode == "full")
                        for flag in ("with_stack", "profile_memory", "record_shapes")
                    )
                ):
                    raise ValueError("Unexpected capture " + key)
    return jobs


def kernel_figure(data, path):
    jobs = check_pair(data)
    g = Figure(
        1000,
        "Kernel work for one warmed request",
        "Rank 0   /   ops-only capture   /   concurrency 1   /  "
        " 128 output tokens   /   one capture per arm and input length",
        data["product"],
    )
    for top, key, case in [
        (161, "W1_ops", "W1   /   128 input tokens"),
        (527, "W3_ops", "W3   /   4,096 input tokens"),
    ]:
        a, b = [jobs[arm]["exports"][key] for arm in ARMS]
        left, right = [r["kernel_work_us_top5"] for r in (a, b)]
        names = [k for k in left if k in right][:5]
        g.rect(42, top - 7, W - 84, 84, "#F0F5F8")
        g.label(56, top + 26, case, 22, INK, 700)
        g.label(56, top + 58, "Counts by arm", 16, MUTED)
        for pos, row, col, lab in zip((450, 831), (a, b), COLORS, NAMES):
            g.label(pos, top + 23, lab, 19, col, 700)
            g.label(
                pos, top + 55, f"{row['ops']:,} host rows   ·   {row['kernels']:,} kernels", 17, INK
            )
        for x, title, anchor in [
            (44, "Kernel type", "start"),
            (376, "Cumulative work  /  ms", "start"),
            (918, "Native", "end"),
            (1048, "RLT", "end"),
            (1190, "Δ ms", "end"),
        ]:
            g.label(x, top + 106, title, 17, MUTED, 700, anchor)
        for tick in (0, 1000, 2000):
            g.rect(376 + tick * 0.201, top + 122, 1, len(names) * 44, GRID)
        for i, k in enumerate(names):
            y = top + 143 + i * 44
            x1, x2 = left[k] / 1000, right[k] / 1000
            g.label(44, y + 6, k, 18, INK, 500)
            for j, v in enumerate([x1, x2]):
                g.rect(376, y - 11 + j * 13, v * 0.201, 9, COLORS[j])
                g.label(918 + 130 * j, y + 6, f"{v:,.1f}", 18, COLORS[j], 700, "end")
            g.label(1190, y + 6, f"{x2 - x1:+.1f}", 18, INK, 500, "end")
    g.rect(42, 856, W - 84, 1, GRID)
    g.label(
        44,
        889,
        "Only kernel types in both top-five lists are paired. Missing entries are not zero.",
        18,
        INK,
        700,
    )
    g.label(
        44,
        923,
        "Kernel durations can overlap across streams. Their sum "
        "is not elapsed time. Host row counts do not measure CPU time.",
        17,
        MUTED,
    )
    g.label(
        44,
        960,
        "Bars share a zero baseline and a 2,000 ms scale. Δ = RLT − "
        "Native. The profiler was disabled for the separate W benchmarks.",
        17,
        MUTED,
    )
    g.save(path)


def refill_figure(data, path):
    jobs = check_pair(data)
    rows = [jobs[arm]["run"]["refill_diagnostic"]["by_index"] for arm in ARMS]
    if any(set(r) != {str(i) for i in range(32)} for r in rows):
        raise ValueError("Expected 32 diagnostic requests per arm")
    g = Figure(
        1042,
        "Time to first token by submission index",
        "W3-C16-N32   /   4,096 input + 128 output tokens "
        "  /   one additional wave per arm with the profiler off",
        data["product"],
    )
    for i, series in enumerate(rows):
        x = 44 + i * 310
        g.label(
            x,
            179,
            NAMES[i] + "   " + f"{median(r['ttft_ms'] for r in series.values()) / 1000:.3f} s",
            25,
            COLORS[i],
            700,
        )
    g.label(44, 206, "Median TTFT for all 32 requests in this diagnostic wave", 17, MUTED)
    for j, title in enumerate(("Queued", "After first scheduling")):
        x = 695 + 190 * j
        for i in range(2):
            g.rect(x, 159 + i * 11, 30, 8, (LIGHT if j == 0 else COLORS)[i])
        g.label(x + 40, 175, title, 17)
    g.rect(695, 192, 3, 15, INK)
    g.label(708, 205, "Client TTFT", 17)
    for group, max_s in enumerate((40, 12)):
        x = 45 + group * 602
        axis = x + 48
        step = 487 / max_s
        g.label(
            x,
            264,
            ("Initial requests   /   0–15", "Refill requests   /   16–31")[group],
            23,
            INK,
            700,
        )
        for t in range(0, max_s + 1, max_s // 4):
            pos = axis + t * step
            g.rect(pos, 311, 1, 572, GRID)
            g.label(pos, 298, str(t) + " s", 16, MUTED, 400, "middle")
        for row in range(16):
            index = row + group * 16
            y = 329 + row * 36
            g.label(x + 22, y + 6, str(index), 17, MUTED, 500, "end")
            for i, series in enumerate(rows):
                r = series[str(index)]
                q, after, total = [
                    r[k] * step / 1000 for k in ("queue_ms", "after_schedule_ms", "ttft_ms")
                ]
                if max(q + after, total) > 487:
                    raise ValueError("Unexpected TTFT outside plot limits")
                yy = y - 12 + i * 14
                g.rect(axis, yy, q, 10, LIGHT[i])
                g.rect(axis + q, yy, after, 10, COLORS[i])
                g.rect(axis + total - 1, yy - 1, 2, 12, INK)
    g.rect(42, 907, W - 84, 1, GRID)
    g.label(
        44,
        940,
        "Compare Native (upper bar) with RLT (lower bar) at each "
        "index. The two cohorts use different horizontal scales.",
        18,
        INK,
        700,
    )
    g.label(
        44,
        974,
        "Bars span engine queue entry to first scheduling, then to the "
        "engine’s first token. Client TTFT uses a separate clock interval.",
        17,
        MUTED,
    )
    g.label(
        44,
        1007,
        "Requests overlap. Each row starts at zero for that request. "
        "This diagnostic is separate from the three-wave benchmark.",
        17,
        MUTED,
    )
    g.save(path)


def strip(g, x, y, width, bins, color):
    """Raster-like activity strip, recording the interval-union fraction per time cell."""
    values = base64.b64decode(bins, validate=True)
    dx = width / len(values)
    rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    g.source.append('<g shape-rendering="crispEdges">')
    for i, v in enumerate(values):
        if v:
            shade = "#" + "".join(f"{round(242 - (242 - c) * v / 255):02x}" for c in rgb)
            g.rect(x + i * dx, y, dx, 14, shade)
    g.source.append("</g>")


def timeline_figure(data, case, path):
    sample = data["cases"][case]
    if "width_ms" not in sample:
        return
    status = "   /   REVIEW REQUIRED" if sample["status"] != "EXTRACTED" else ""
    g = Figure(
        1208,
        case + "    /    Rank 0 request timeline" + status,
        "Warmed single request   /   ops-only   /   darker "
        "cells mark more recorded activity   /   times in ms",
        data["product"],
    )
    labels = {
        "cpu": "CPU op thread",
        "runtime": "Runtime API thread",
        "stream": "NPU stream",
        "kernels": "NPU kernels",
        "hccl": "HCCL kernels",
    }
    left, width = 239, 821
    for section, (mode, heading, span) in enumerate(
        (
            ("overview", "From request submission", sample["width_ms"]),
            ("zoom", "From the first observed token", sample["zoom_ms"]),
        )
    ):
        y = 174 + section * 446
        g.label(44, y, heading, 23, INK, 700)
        g.label(1194, y, "Union (ms)", 16, MUTED, 700, "end")
        for j in range(6):
            g.label(left + width * j / 5, y + 28, f"{span * j / 5:,.1f}", 16, MUTED, 400, "middle")
        for i, arm in enumerate(ARMS):
            info = sample["arms"][arm]
            top = y + 64 + i * 182
            g.label(44, top, NAMES[i], 20, COLORS[i], 700)
            first, end = info["first_ms"], info["end_ms"]
            lanes = info[mode]
            if mode == "overview":
                note = f"First token   {first:,.1f} ms      /      End   {end:,.1f} ms"
            else:
                gap = lanes.get("kernels", {}).get("longest_internal_gap_ms")
                note = "Largest internal gap between recorded kernels    " + (
                    f"{gap[1]:.3f} ms at +{gap[0]:.3f} ms" if gap else "N/A"
                )
            g.label(left, top, note, 17, MUTED, 600)
            for j, (lane, label) in enumerate(labels.items()):
                v = top + 16 + 25 * j
                g.label(44, v + 13, label, 16)
                rec = lanes.get(lane)
                active = end / span if mode == "overview" else 1
                if rec:
                    g.rect(left, v, active * width, 14, "#F2F2F2")
                    strip(g, left, v, width, rec["bins"], COLORS[i])
                g.label(
                    1192, v + 13, f"{rec['union_ms']:,.2f}" if rec else "N/A", 16, INK, 400, "end"
                )
            if mode == "overview":
                g.rect(left + width * first / span - 1, top + 10, 2, 128, WARM)
                g.rect(left + width * end / span - 1, top + 10, 2, 128, INK)
            elif gap:
                x = left + width * (gap[0] + gap[1] / 2) / span
                g.source.append(f'<path d="M{x - 6:.2f},{top + 81} h12 l-6,9 Z" fill="{WARM}"/>')
    g.rect(44, 1032, 1152, 1, GRID)
    g.label(
        44,
        1066,
        "Orange line = first token seen by the client. Dark line = client "
        "completion. Orange triangle = largest internal kernel gap.",
        17,
        INK,
        600,
    )
    g.label(
        44,
        1099,
        "These client boundaries can overlap asynchronous decode. "
        "They do not locate an exact device-side phase transition.",
        17,
        MUTED,
    )
    g.label(
        44,
        1133,
        "Top three tracks use the most active thread or stream in each "
        "class. Kernel rows merge overlapping intervals across streams.",
        17,
        MUTED,
    )
    g.label(
        44,
        1167,
        "HCCL is a kernel subset. Gaps indicate missing kernel "
        "coverage, not proven device idleness. N/A means unresolved.",
        17,
        MUTED,
    )
    g.save(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    data = json.loads(args.report.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    if "cases" in data:
        for key in ("W1", "W3"):
            if key in data["cases"]:
                timeline_figure(data, key, args.out / (key + ".svg"))
    else:
        kernel_figure(data, args.out / "kernels.svg")
        refill_figure(data, args.out / "refill.svg")


if __name__ == "__main__":
    main()
