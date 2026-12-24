"""Regenerate both review figures from the unmodified, per-case summaries.

Run with Pillow and the default DejaVu Sans fonts. Optional FONT_DIR override.
"""

import csv
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path(os.environ.get("FONT_DIR", "/usr/share/fonts/truetype/dejavu"))
INK, SUB, RULE = "#112d3c", "#476477", "#d9e4e9"
TEAL, NAVY, GOLD = "#006b62", "#305a88", "#9a5119"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def rows(src):
    with (ROOT / "raw" / src).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@lru_cache(maxsize=None)
def font(size, heavy):
    return ImageFont.truetype(
        str(FONTS / ("DejaVuSans" + ("-Bold" if heavy else "") + ".ttf")), size
    )


class Chart:
    def __init__(self, width, height):
        self.image = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.end = width - 38

    def label(self, x, y, txt, size=21, color=INK, bold=False, anchor="lm", limit=None):
        face = font(size, bold)
        box = self.draw.textbbox((x, y), txt, font=face, anchor=anchor)
        assert (
            min(box) >= 0 and box[2] <= self.image.width and box[3] < self.image.height
        ), (txt, box)
        assert not limit or (box[2] - box[0] <= limit), (txt, box, limit)
        self.draw.text((x, y), txt, font=face, anchor=anchor, fill=color)

    def rule(self, y):
        self.draw.line((38, y, self.end, y), fill=RULE, width=2)

    def save(self, name):
        self.image.save(OUT / (name + ".png"), optimize=True)


def w4():
    data = {r["arm"]: r for r in rows("cells.csv") if r["case"] == "W4-c32-n64"}
    assert len(data) == 5 and all(
        int(r["windows"]) == 3 and r["valid"] == "True" for r in data.values()
    )
    p = Chart(1512, 765)

    def val(a, field):
        return float(data[a][field])

    def drop(field):
        return 100 * (1 - val("F", field) / val("H", field))

    p.label(
        38,
        43,
        "INKLING   /   W4     •     4,096 + 128 tokens     •     C32     •     64 requests per window",
        22,
        TEAL,
        True,
    )
    p.label(
        38, 108, "Splitting prefill and decode lowers TPOT at a cost", 43, INK, True
    )
    p.label(
        38,
        164,
        "Compared with two colocated replicas, RLT with padded graphs serves fewer tokens per second.",
        25,
        SUB,
    )
    p.rule(205)
    x = [560, 821, 1081, 1341]
    fields = [
        ("TPOT P95", "tpot_p95", 1, "ms  ↓"),
        ("Output", "tps", 1, "tok/s  ↑"),
        ("TTFT P95", "ttft_p95", 1000, "s  ↓"),
        ("E2E P95", "e2e_p95", 1000, "s  ↓"),
    ]
    p.label(38, 256, "2 × H100 SXM   ·   TP1 per process", 21, SUB, True, limit=427)
    for xc, (title, _, _, unit) in zip(x, fields):
        p.label(xc, 237, title, 23, INK, True, "mm")
        p.label(xc, 271, unit, 21, SUB, False, "mm")
    for i, (arm, desc, col) in enumerate(
        [
            ("H", "RLT   /   two replicas", NAVY),
            ("F", "RLT PD   /   padded, sparse", TEAL),
            ("S", "Native PD   /   sparse", SUB),
            ("G", "RLT PD   /   exact, dense", SUB),
            ("A", "Native PD   /   dense", SUB),
        ]
    ):
        yc = 326 + i * 67
        if i == 2:
            p.rule(yc - 33)
        p.label(42, yc, arm, 26, col, True)
        p.label(90, yc, desc, 21, col if i < 2 else INK, i < 2, limit=362)
        for xc, (_, key, scale, _) in zip(x, fields):
            v = val(arm, key)
            p.label(xc, yc - 6, f"{v / scale:,.2f}", 25, col, True, "mm")
            x0 = xc - 98
            p.draw.rounded_rectangle((x0, yc + 14, x0 + 196, yc + 21), 3, "#ebf0f3")
            p.draw.rounded_rectangle(
                (
                    x0,
                    yc + 14,
                    x0 + round(196 * v / max(val(a, key) for a in data)),
                    yc + 21,
                ),
                3,
                col,
            )
    p.rule(640)
    p.label(
        38,
        676,
        f"F vs H     TPOT P95  −{drop('tpot_p95'):.1f}%      ·      Output  −{drop('tps'):.1f}%      ·      TTFT P95  +{-drop('ttft_p95'):.1f}%      ·      E2E P95  +{-drop('e2e_p95'):.1f}%",
        24,
        TEAL,
        True,
    )
    p.label(
        38,
        727,
        "Medians of three unprofiled windows. Each column starts at zero. All arms use two GPUs.    H100 run 59f7df4",
        21,
        SUB,
    )
    p.save("w4")


def grid():
    p = Chart(1752, 1235)
    src = rows("w-comparison.csv")
    by_key = {(r["arm"], r["ref"], r["case"]): r for r in src}
    cases = [r["case"] for r in src if (r["arm"], r["ref"]) == ("G", "A")]
    assert len(cases) == len(set(cases)) == 14
    p.label(
        38,
        42,
        "INKLING   /   W1–W7     •     H100 SXM × 2     •     1P1D     •     TP1 + TP1",
        23,
        TEAL,
        True,
    )
    p.label(38, 109, "RLT vs native vLLM on the same graph grids", 45, INK, True)
    p.label(
        38,
        167,
        "Each score compares medians over three windows per arm. Higher is better. Native = 100%, reference threshold = 95%.",
        26,
        SUB,
    )
    p.rule(207)
    p.label(40, 253, "Workload", 24, INK, True)
    p.label(40, 310, "Case", 21, SUB, True)
    p.label(181, 310, "C × N", 21, SUB, True, "mm")
    keys = ("tps", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95")
    names = ("Output", "TTFT p50", "TTFT p95", "TPOT p50", "TPOT p95")
    for i, (arm, ref, title) in enumerate(
        [
            ("G", "A", "G / A     Exact decode  ·  dense"),
            ("F", "S", "F / S     Padded decode  ·  sparse"),
        ]
    ):
        x0, dx = 284 + i * 726, 141
        p.label(x0 + 350, 253, title, 27, NAVY if i == 0 else TEAL, True, "mm")
        group = [by_key[arm, ref, key] for key in cases]
        for j, name in enumerate(names):
            p.label(x0 + j * dx + 68, 310, name, 20, SUB, True, "mm")
        counts = [0] * len(keys)
        total = 0
        for n, r in enumerate(group):
            y = 363 + n * 48
            if i == 0:
                name, c, num = r["case"].split("-")
                p.label(40, y, name, 22, INK, True)
                p.label(181, y, c[1:] + " × " + num[1:], 21, SUB, False, "mm")
            missing = r["threshold_status"] == "INCOMPLETE"
            total += not missing
            for j, k in enumerate(keys):
                x = x0 + j * dx
                v = float(r[k + "_pct"])
                if missing:
                    bg, fg, txt = "#e8edf1", SUB, ("63/64" if j == 2 else "—")
                else:
                    counts[j] += v >= 95
                    bg, fg = (
                        ("#b5ded8", "#005550")
                        if v >= 100
                        else ("#e0f2ef", TEAL)
                        if v >= 95
                        else ("#f9e8ce", "#824210")
                        if v >= 85
                        else ("#f8d4cb", "#9c301b")
                    )
                    txt = f"{v:.1f}%"
                p.draw.rounded_rectangle((x, y - 21, x + dx - 5, y + 21), 5, bg)
                p.label(x + 68, y, txt, 22, fg, True, "mm", 133)
        for j, hits in enumerate(counts):
            p.label(x0 + j * dx + 68, 1055, f"{hits}/{total}", 23, INK, True, "mm")
    p.label(40, 1055, "At least 95%", 22, INK, True)
    p.rule(1090)
    p.label(
        38,
        1125,
        "Output = RLT / native. Latency = native / RLT. Teal meets 95%, amber and red fall short. Colors use unrounded scores.",
        22,
        SUB,
    )
    p.label(
        38,
        1166,
        "F completed 63 of 64 requests in W5 C8 round 1. All three windows are archived, and the case is excluded from F / S scoring.",
        22,
        SUB,
    )
    p.label(
        38,
        1205,
        "C = concurrency, N = requests. W6 and W7 use a new public ShareGPT freeze.    H100 run 59f7df4",
        21,
        SUB,
    )
    p.save("w1-w7")


if __name__ == "__main__":
    w4()
    grid()
