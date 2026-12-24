"""Small drawing helpers for the offline figures. Pillow and Noto Sans CJK or Liberation Sans."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

INK = "#102f44"
SLATE = "#456378"
LIGHT = "#e6eff1"
BONE = "#f5f9fa"
TEAL = "#006e66"
RED = "#b93d22"
AMBER = "#865406"
WHITE = "#ffffff"
BLUE = "#2a5e98"
DIM = "#8ba2ae"


@lru_cache(maxsize=128)
def font(size, bold, cjk):
    if cjk:
        name = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-"
            + ("Bold" if bold else "Regular")
            + ".ttc"
        )
        return ImageFont.truetype(name, size, index=2)
    name = (
        "/usr/share/fonts/truetype/liberation/LiberationSans-"
        + ("Bold" if bold else "Regular")
        + ".ttf"
    )
    if not Path(name).exists():
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


def palette(val):
    if val is None:
        return "#f3f6f7", SLATE
    if val >= 100:
        p = min(1, (val - 100) / 42)
        return blend("#e5f2f0", "#a5d8d0", p), "#00594f"
    if val >= 95:
        return "#faf3df", AMBER
    p = min(1, (95 - val) / 50)
    return blend("#faebe7", "#efc0b5", p), "#a93116"


def blend(a, b, p):
    return "#" + "".join(
        "%02x" % int((1 - p) * int(a[k : k + 2], 16) + p * int(b[k : k + 2], 16))
        for k in (1, 3, 5)
    )


class Canvas:
    def __init__(self, width, height, scale=1.4):
        self.width = width
        self.height = height
        self.sc = scale
        self.img = Image.new("RGB", (int(width * scale), int(height * scale)), "white")
        self.draw = ImageDraw.Draw(self.img)

    def rect(self, x, y, w, h, color, rad=0):
        s = self.sc
        box = [int(t * s) for t in (x, y, x + w, y + h)]
        if rad:
            self.draw.rounded_rectangle(box, round(rad * s), fill=color)
        else:
            self.draw.rectangle(box, fill=color)

    def line(self, x, y, x2, y2, color=LIGHT, w=1):
        self.draw.line(
            [round(v * self.sc) for v in (x, y, x2, y2)],
            fill=color,
            width=max(1, round(w * self.sc)),
        )

    def label(self, x, y, text, size=20, color=INK, bold=False, anchor="lm", maxw=None):
        s = self.sc
        text = str(text)
        cjk = any(ord(t) >= 0x3000 for t in text)
        f = font(round(size * s), bold, cjk)
        pixels = self.draw.textlength(text, font=f)
        if maxw and pixels > maxw * s:
            f = font(int(size * s * (maxw * s / pixels)), bold, cjk)
        self.draw.text(
            (int(s * x), int(s * y)), text, font=f, fill=color, anchor=anchor
        )

    def save(self, p):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.img.save(p, format="PNG", compress_level=6)
        return p
