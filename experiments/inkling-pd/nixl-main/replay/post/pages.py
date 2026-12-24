"""Draw active state and physical page costs using independently checked endpoints."""

from pathlib import Path
import argparse
import csv
from art import Canvas, INK, SLATE, TEAL, BLUE, LIGHT, AMBER


def render(summary, dest, zh):
    with (summary / "layout-anchors.csv").open() as f:
        items = list(csv.DictReader(f))
    by_len = {}
    for row in items:
        n = int(row["prompt"])
        meta = tuple(
            int(row[k])
            for k in [
                "attn_active",
                "conv_active",
                "attn_physical",
                "conv_physical",
                "attn_pages",
                "conv_pages",
            ]
        )
        assert by_len.setdefault(n, meta) == meta
    assert sorted(by_len) == [32, 65, 128, 512, 513, 4096]
    mib = 2**20
    w = 1470
    c = Canvas(w, 864)

    def tx(a, b):
        return a if zh else b

    c.label(
        42,
        39,
        "04    /    #261     •     Inkling-2 Mini VarLoop      /     BF16",
        19,
        TEAL,
        True,
    )
    c.label(
        w - 42, 39, "TP1  +  TP1    /    NIXL     •     MiB", 19, SLATE, False, "rm"
    )
    c.label(
        42,
        96,
        tx(
            "多一个输入 token，要多搬多少状态",
            "How much does one more prompt token cost?",
        ),
        36,
        INK,
        True,
    )
    c.label(
        42,
        149,
        tx(
            "每条横条表示一次请求的完整页面载荷。有效区间由逐层 KV 和 Short Conv 历史计算，其余字节随物理页一起传输。",
            "Bars show a single request’s NIXL page payload. Live bytes come from the attention span and convolution history of each cache owner.",
        ),
        19,
        SLATE,
        maxw=w - 84,
    )
    shades = [TEAL, BLUE, "#b9cbd6"]
    for x, col, name in zip(
        [44, 347, 650],
        shades,
        [
            "Attention KV",
            tx("Short Conv 历史", "Short Conv history"),
            tx("物理页其余字节", "Other page bytes"),
        ],
    ):
        c.rect(x, 190, 19, 19, col, 4)
        c.label(x + 28, 200, name, 18, SLATE)
    for x, txt, anchor in [
        (43, tx("输入长度", "Prompt"), "lm"),
        (1060, tx("有效 MiB", "Live MiB"), "rm"),
        (1187, tx("页数", "Pages"), "rm"),
        (1310, tx("实传 MiB", "Sent MiB"), "rm"),
        (1427, tx("倍数", "Ratio"), "rm"),
    ]:
        c.label(x, 260, txt, 18, SLATE, True, anchor)
    for t in [0, 100, 200, 300]:
        x = 173 + t * 2.51
        c.line(x, 279, x, 641, LIGHT)
        c.label(x, 260, str(t), 16, SLATE, False, "mm")
    for i, (n, (a, b, d, e, p, q)) in enumerate(sorted(by_len.items())):
        y = 309 + 60 * i
        c.label(46, y, f"{n:,}", 23, INK, True)
        x = 173
        for v, col in zip((a, b, d + e - a - b), shades):
            ww = v / mib * 2.51
            if ww > 0:
                c.rect(x, y - 15, ww, 29, col)
            x += ww
        assert d + e == (p + q) * 2 * mib
        factor = (d + e) / (a + b)
        for xpos, txt, col in [
            (1060, f"{(a + b) / mib:.2f}", INK),
            (1187, str(p + q), SLATE),
            (1310, f"{(d + e) / mib:.0f}", INK),
            (1427, f"{factor:.2f}×", AMBER if factor > 2 else TEAL),
        ]:
            c.label(xpos, y, txt, 21, col, True, "rm")
    a, b = by_len[512], by_len[513]
    extra = sum(b[2:4]) - sum(a[2:4])
    more = sum(b[:2]) - sum(a[:2])
    assert extra == 24 * mib and more == 192 * 1024
    c.rect(42, 676, w - 84, 104, "#eff6f7", 10)
    c.label(
        64,
        706,
        tx(
            "512 → 513  |  有效状态增加 192 KiB，NIXL 载荷增加 24 MiB",
            "512 → 513   |   192 KiB more live state, 24 MiB more NIXL payload",
        ),
        24,
        INK,
        True,
    )
    c.label(
        64,
        749,
        tx(
            "6 个 Attention 组各跨入一个新页。6 个 Short Conv 组的最近 3 个位置又横跨两页，合计增加 12 个 2 MiB 物理页。",
            "Six attention groups open a new page. The last three positions straddle two pages in each of six convolution groups, adding 12 pages in total.",
        ),
        19,
        SLATE,
        maxw=w - 131,
    )
    c.label(
        42,
        823,
        tx(
            "页边界效应与 CUDA Graph 的行补齐分别统计。载荷按描述符累计，不包含 NVLink 协议开销，未对有效状态裁剪做测速。",
            "The page effect is independent of graph row padding. Payload excludes link overhead. No trimmed-transfer speedup was measured.",
        ),
        18,
        SLATE,
        maxw=w - 84,
    )
    c.save(dest / ("handoff-pages-" + ("zh" if zh else "en") + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    for lang in (True, False):
        render(a.summary, a.dest, lang)
