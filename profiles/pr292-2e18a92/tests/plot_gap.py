"""Draw both service orders directly from the archived paired summaries."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parents[1]
with (here / "h100/readback/reports/gap-summary/medians.csv").open() as handle:
    rows = {(r["left"], r["work"]): r for r in csv.DictReader(handle)}
image = Image.new("RGB", (1800, 944), "white")
draw = ImageDraw.Draw(image)
ink = "#122F45"
muted = "#466379"
teal = "#006B63"
slate = "#58748E"
border = "#DAE6EC"
light = "#F0F8F7"


def label(x, y, txt, size=25, bold=False, color=ink, anchor="lm"):
    file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    font = ImageFont.truetype(file, size)
    draw.text((x, y), txt, fill=color, font=font, anchor=anchor)


label(55, 51, "PR #292     /     SHARED TP GRAPH DISPATCH", 22, True, teal)
label(1744, 51, "Inkling-2 Mini VarLoop    /    2 × H100 SXM    /    TP2", 23, False, muted, "rm")
label(53, 116, "Decode beyond the largest FULL bucket", 49, True)
label(
    55,
    174,
    "Both runs cap FULL at 4 rows. The fourth commit reuses a shared "
    "PIECEWISE graph before committing to replay.",
    26,
    False,
    muted,
)
x0 = 494
for x, title, anchor in [
    (55, "Requests", "lm"),
    (285, "Run order", "lm"),
    (x0, "Output tok/s", "lm"),
    (1206, "Eager", "rm"),
    (1374, "PIECEWISE", "rm"),
    (1530, "Ratio", "rm"),
    (1740, "TPOT p95", "rm"),
]:
    label(x, 255, title, 23, True, ink, anchor)
for x, c, name in [(x0, slate, "Eager on miss"), (x0 + 272, teal, "PIECEWISE on miss")]:
    draw.rectangle((x, 208, x + 27, 222), c)
    label(x + 38, 215, name, 19, False, muted)
for group, (work, title, bucket) in enumerate(
    [("d5", "5 rows", 8), ("d8", "8 rows", 8), ("d12", "12 rows", 16)]
):
    start = 285 + group * 149
    draw.rectangle((40, start, 1760, start + 148), light if group % 2 == 0 else "#FFFFFF")
    draw.line((40, start, 1760, start), border, 2)
    label(55, start + 53, title, 30, True)
    label(55, start + 94, f"Bucket {bucket}", 22, False, muted)
    for i, order in enumerate(("C → J", "J → C")):
        r = rows["gap-C" + str(i + 1), work]
        c, j = float(r["output_tps_base"]), float(r["output_tps_after"])
        y = start + 40 + i * 67
        label(285, y, order, 24, False, muted)
        for count, cy, color in ((c, y - 10, slate), (j, y + 10, teal)):
            draw.rounded_rectangle((x0, cy - 7, x0 + count * 0.845, cy + 7), radius=4, fill=color)
        label(1206, y, f"{c:.1f}", 27, False, slate, "rm")
        label(1374, y, f"{j:.1f}", 27, True, teal, "rm")
        label(1530, y, f"{j / c:.2f}×", 28, True, teal, "rm")
        label(1740, y, f"{float(r['tpot_p95_ms_pct']):.1f}%", 27, True, teal, "rm")
draw.line((40, 732, 1760, 732), border, 2)
label(
    55,
    780,
    "32 input / 48 output tokens. Medians of 3 warmed HTTP windows per "
    "service. C uses eager on a miss. J tries PIECEWISE.",
    23,
    False,
    muted,
)
label(
    55,
    828,
    "Each ratio is J / C. TPOT p95 shows the relative change from C. The "
    "same time and throughput units apply to both orders.",
    23,
    False,
    muted,
)
label(
    55,
    892,
    "Keep FULL buckets for common widths. At 8 rows, J reached 46–47% of "
    "regular FULL throughput in a separate run.",
    24,
    True,
)
image.save(here / "h100/full-miss-en.png")
