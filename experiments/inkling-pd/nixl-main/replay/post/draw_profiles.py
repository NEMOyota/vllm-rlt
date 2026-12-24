"""Paired, calibrated, same-axis Kineto timelines. No artificial fill between events."""

from __future__ import annotations
import argparse
from pathlib import Path
from math import log10, floor, ceil
from art import Canvas, INK, TEAL, BLUE, RED, SLATE, WHITE, BONE
from phase import LABELS, TASKS, SHAPES, PAIRS, compile_all, active, clip
from trace_reduce import merge
from reduce import table

WIDTH = 1760
LEFT = 249
END = 1718
TOP = 121
LANE_H = 24
GROUP = 287
PURPLE = "#645aae"
GOLD = "#bf7019"
MODES = {"ops": "CPU + CUDA ops", "full": "CPU + CUDA ops, shapes, stacks, memory"}


def tick_bounds(a, b):
    desired = (b - a) / 8
    order = 10 ** floor(log10(desired))
    step = min(k * order for k in (1, 2, 2.5, 5, 10) if k * order >= desired)
    return floor(a / step) * step, ceil(b / step) * step, step


def gpu_gap(d):
    # Maximum gap in kernel/copy activity between GPU observations, only within the 1→2 window.
    f = d["info"]["first_us"]
    t = f + d["info"]["first_decode_us"]
    intervals = merge([span for r in d["legs"].values() for span in active(r)])
    g = clip([(x[1], y[0]) for x, y in zip(intervals, intervals[1:])], f, t)
    return max(g, key=lambda x: x[1] - x[0]) if g else None


def draw(data, pair, work, mode, dest):
    a, b = pair
    look = [data[i, work, mode] for i in pair]
    if not all(d["info"]["first_decode_us"] for d in look):
        return None
    dur = max(d["info"]["request_us"] for d in look)
    late = max(d["info"]["first_decode_us"] for d in look)
    left_zoom = -min(13500, max(4500, late * 0.25))
    right_zoom = late + max(3200, late * 0.1)
    c = Canvas(WIDTH, 1550, scale=1.15)
    c.label(
        38,
        34,
        "#261   /   H100 SXM × 2     ·     BF16     /     SINGLE REQUEST",
        17,
        TEAL,
        True,
    )
    c.label(END, 35, MODES[mode] + "     /     Instrumented", 17, SLATE, False, "rm")
    c.label(38, 80, f"{LABELS[a]}    vs    {LABELS[b]}", 33, INK, True)
    c.label(END, 79, f"{work}     ·     {SHAPES[work]} tokens", 24, INK, True, "rm")
    c.line(38, 108, END, 108)

    def diagram(index, caption, mn, mx):
        top = TOP + index * 666
        c.label(38, top + 15, caption, 21, TEAL, True)
        c.label(
            END,
            top + 15,
            "ms  ·  aligned to " + ("token 1" if index else "client submission"),
            17,
            SLATE,
            False,
            "rm",
        )
        lo, hi, dx = tick_bounds(mn, mx)
        factor = (END - LEFT) / (hi - lo)

        def proj(t):
            return LEFT + (t - lo) * factor

        ticks = [lo + j * dx for j in range(round((hi - lo) / dx) + 1)]
        for t in ticks:
            c.label(proj(t), top + 48, f"{t / 1000:g}", 15, SLATE, False, "mm")
        c.line(LEFT, top + 62, END, top + 62, SLATE)
        for j, d in enumerate(look):
            info = d["info"]
            shift = info["first_us"] if index else 0
            t1 = info["first_us"] - shift
            t2 = t1 + info["first_decode_us"]
            y = top + 67 + GROUP * j
            end = y + 257
            c.rect(35, y, 184, 32, "#e1efef", 6)
            c.label(
                46,
                y + 16,
                info["arm"] + "    " + LABELS[info["arm"]],
                17,
                TEAL,
                True,
                maxw=166,
            )
            gap = gpu_gap(d)
            if index:
                tail = (
                    f"Longest uncovered gap   {(gap[1] - gap[0]) / 1e3:.2f} ms"
                    if gap
                    else "No internal gap recorded"
                )
                stat = f"Token 1 to 2    {info['first_decode_us'] / 1000:.2f} ms"
            else:
                tail = f"TTFT   {info['first_us'] / 1000:.2f} ms"
                stat = f"Last token   {info['e2e_us'] / 1000:.2f} ms"
            c.label(LEFT, y + 17, tail, 17, SLATE, True)
            c.label(END, y + 17, stat, 18, INK, True, "rm")
            c.rect(LEFT, y + 36, END - LEFT, end - y - 36, BONE)
            x0 = proj(max(-shift, lo))
            x1 = proj(t1)
            x2 = proj(t2)
            x3 = proj(min(hi, info["e2e_us"] - shift))
            if x1 > x0:
                c.rect(x0, y + 36, x1 - x0, end - y - 36, "#f0f3fb")
            c.rect(x1, y + 36, x2 - x1, end - y - 36, "#fbf0d9")
            if x3 < END:
                c.rect(x3, y + 36, END - x3, end - y - 36, WHITE)
            for tick in ticks:
                c.line(proj(tick), y + 36, proj(tick), end, "#cedde1")
            for side, role in enumerate(("P", "D")):
                box = y + 50 + side * 105
                leg = d["legs"].get(role)
                if not leg:
                    c.label(42, box + 28, "D   ·   no transfer", 17, SLATE, False)
                    c.label(
                        LEFT + 12,
                        box + 28,
                        "Colocated request. The other replica remains idle at C1.",
                        17,
                        SLATE,
                        False,
                    )
                    continue
                tracks = leg["bands"]
                tids = leg.get("tids") or []
                ti = tids[0] if tids else "all"
                rt = tracks.get("thread-runtime-" + ti, tracks.get("runtime", []))
                thread = "T" + ti if "thread-runtime-" + ti in tracks else "all"
                stream = (leg.get("streams") or ["?"])[0]
                c.label(
                    44, box + 36, role if len(d["legs"]) > 1 else "L", 23, INK, True
                )
                rows = [
                    (
                        "CPU   T" + ti,
                        [
                            (tracks.get("model", []), BLUE),
                            (tracks.get("control", []), PURPLE),
                            (tracks.get("sample", []), GOLD),
                        ],
                    ),
                    (
                        "CUDA API   " + thread,
                        [(rt, SLATE), (tracks.get("host_sync", []), RED)],
                    ),
                    (
                        "GPU   stream " + stream,
                        [(tracks.get("stream-" + stream, []), TEAL)],
                    ),
                    (
                        "GPU   all streams",
                        [
                            (tracks.get("kernel", []), TEAL),
                            (tracks.get("copy", []), PURPLE),
                        ],
                    ),
                ]
                for ri, (name, seq) in enumerate(rows):
                    sy = box + ri * LANE_H
                    c.label(80, sy, name, 15, SLATE, False, maxw=157)
                    for spans, col in seq:
                        for t, u in clip(spans, lo + shift, hi + shift):
                            L = proj(t - shift)
                            R = proj(u - shift)
                            c.rect(L, sy - 6, max(0.15, R - L), 12, col)
                c.line(39, box + 90, END, box + 90, "#d6e3e8")
            for t, col in [(t1, GOLD), (t2, GOLD)]:
                c.line(proj(t), y + 36, proj(t), end, col, 1.3)
            if index and gap:
                u, v = gap
                xgap, ygap = proj(u - shift), proj(v - shift)
                yy = end + 7
                c.line(xgap, yy, ygap, yy, RED, 2.2)
                for xx in (xgap, ygap):
                    c.line(xx, yy - 5, xx, yy + 4, RED, 2.2)
            if not index and lo < info["e2e_us"] < hi:
                px = proj(info["e2e_us"])
                c.line(px, y + 36, px, end, INK, 1.5)

    diagram(0, "01     Full request   /   from submission to the final token", 0, dur)
    diagram(
        1, "02     Handoff   /   the first two output tokens", left_zoom, right_zoom
    )
    c.line(38, 1451, END, 1451)
    colors = [
        (BLUE, "Runner"),
        (PURPLE, "Connector / copy"),
        (GOLD, "Sample / token pair"),
        (TEAL, "GPU activity"),
        (SLATE, "Runtime"),
        (RED, "Host sync / gap bracket"),
    ]
    for j, (col, name) in enumerate(colors):
        x = 42 + j * 277
        c.rect(x, 1470, 16, 14, col, 2)
        c.label(x + 23, 1477, name, 17, SLATE)
    c.label(
        42,
        1513,
        "Gold band spans token 1 to 2. The bracket marks the longest interval with no traced GPU kernel or copy in that band. Time spent outside Kineto can include transport.",
        17,
        SLATE,
        maxw=1660,
    )
    filename = f"{a}-{b}-{work}-{mode}.png"
    c.save(dest / filename)
    return dict(
        reference=a,
        test=b,
        workload=work,
        mode=mode,
        file=filename,
        first_ms=look[0]["info"]["first_us"] / 1e3,
        second_ms=look[1]["info"]["first_us"] / 1e3,
        before_gap_ms=look[0]["info"]["first_decode_us"] / 1e3,
        after_gap_ms=look[1]["info"]["first_decode_us"] / 1e3,
        before_uncovered_us=(lambda p: p[1] - p[0] if p else None)(gpu_gap(look[0])),
        after_uncovered_us=(lambda p: p[1] - p[0] if p else None)(gpu_gap(look[1])),
    )


def all_plots(src, dest):
    data = compile_all(src, dest)
    plots = []
    for a, b in PAIRS:
        for t in TASKS:
            for m in ("ops", "full"):
                if (a, t, m) in data and (b, t, m) in data:
                    v = draw(data, (a, b), t, m, dest)
                    if v:
                        plots.append(v)
    table(dest / "panels.csv", plots)
    print(len(plots), "profile comparisons")
    return plots


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    all_plots(args.src, args.dest)
