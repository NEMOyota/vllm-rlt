"""Render W case-by-case comparisons. Only the explicitly declared matched deployments get a 95% scorecard."""

from __future__ import annotations
from pathlib import Path
from collections import OrderedDict
import argparse
import csv
import re
from art import Canvas, INK, SLATE, TEAL, RED, AMBER, LIGHT, BONE, palette
from reduce import RATIOS, ratio

ARMS = "AGSFH"
METRICS = dict(zip(RATIOS, ("Output", "TTFT P50", "TTFT P95", "TPOT P50", "TPOT P95")))
METRICS.update(
    gap1_p50="Gap P50",
    gap1_p95="Gap P95",
    e2e_p50="E2E P50",
    e2e_p95="E2E P95",
    itl_p50="ITL P50",
    itl_p95="ITL P95",
    itl_p99="ITL P99",
    tt8_p50="TT8 P50",
    read_ms="NIXL read",
    post_ms="Post",
    bytes_per_req="MiB / READ",
    requests_s="Req/s",
    itl_coverage_pct="ITL coverage",
    rest_tpot_p50="Later TPOT",
)
COHORT = [("A", "G"), ("S", "F"), ("H", "G"), ("H", "F"), ("G", "F"), ("A", "S")]
DIMENSIONS = {
    1: "128 / 128",
    2: "128 / 128",
    3: "4096 / 128",
    4: "4096 / 128",
    5: "1024 / 512",
    6: "ShareGPT ≤512",
    7: "ShareGPT ≤512",
}


def rows(file):
    if not file.exists():
        return []
    with file.open() as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in (None, "", "NA") else None


def value(row, k):
    val = num(row.get(k))
    return val / 1048576 if val is not None and k == "bytes_per_req" else val


def fmt(x, dp=1, percent=False):
    if x is None:
        return "—"
    if percent and (94.9 <= x < 95 or 99.9 <= x < 100) and round(x, dp) in (95, 100):
        return "<" + f"{round(x):.0f}%"
    return f"{x:,.{dp}f}" + ("%" if percent else "")


def dim(case):
    w, c, n = map(int, re.match(r"W(\d)-c(\d+)-n(\d+)$", case).groups())
    return "W" + str(w), DIMENSIONS[w], f"{c} / {n}"


def corpus(root):
    v = {(r["arm"], r["case"]): r for r in rows(root / "cells.csv")}
    ks = list(OrderedDict.fromkeys(k for a, k in v if k.startswith("W")))
    return v, ks


def line(c, left, y, right=None, size=18):
    c.label(
        36, y, left, size, SLATE, maxw=c.width - 80 if not right else c.width * 0.70
    )
    if right:
        c.label(c.width - 36, y, right, size, SLATE, False, "rm", maxw=c.width * 0.23)


def scores(root, dest, zh=True, subset=None):
    source, keys = corpus(root)
    want = "AGSF"
    assert len(keys) == 14 and all((a, k) in source for a in want for k in keys)
    if not subset:
        assert all(source[a, k]["windows"] == "3" for a in want for k in keys)
    pairs = COHORT[:2]
    w = 1790
    y0 = 251
    rowh = 54
    step = 129
    c = Canvas(w, 1207)
    c.label(36, 36, "01    /    #261     •     W1 – W7     /     1P1D", 19, TEAL, True)
    c.label(
        w - 36,
        36,
        "H100 SXM × 2     /     Inkling-2 Mini VarLoop     /     BF16",
        19,
        SLATE,
        False,
        "rm",
    )
    c.label(
        36,
        88,
        "同一套捕获桶下，RLT 达到原生 vLLM 的多少"
        if zh
        else "RLT against native vLLM with matched capture sizes",
        36,
        INK,
        True,
    )
    if subset:
        line(c, subset, 137)
    else:
        line(
            c,
            "每项取三个正式窗口的中位数。吞吐用 RLT 除以原生，时延用原生除以 RLT。全部五项达到 95% 才计入通过工况。"
            if zh
            else "I compare three-run medians. Throughput uses RLT / native, latency uses native / RLT. A row clears the reference only if all five ratios reach 95%.",
            137,
        )
    for pos, v in [
        (38, "负载" if zh else "Case"),
        (116, "输入 / 输出" if zh else "Input / output"),
        (303, "并发 / 请求" if zh else "Conc. / reqs"),
    ]:
        c.label(pos, 222, v, 18, SLATE, True)
    totals = []
    for ip, (r, a) in enumerate(pairs):
        x0 = 437 + ip * 672
        c.rect(x0, 168, step * 5 - 4, 37, "#edf5f5", 6)
        title = (
            (
                "G / A     密集捕获 · RLT 精确回放"
                if zh
                else "G / A     Dense captures · RLT exact"
            )
            if ip == 0
            else (
                "F / S     稀疏捕获 · RLT 两端补齐"
                if zh
                else "F / S     Sparse captures · RLT padding on both ends"
            )
        )
        c.label(x0 + 12, 186, title, 18, TEAL, True)
        for ik, key in enumerate(RATIOS):
            c.label(
                x0 + ik * step + step / 2 - 2,
                224,
                "吞吐" if zh and key == "tps" else METRICS[key],
                18,
                SLATE,
                True,
                "mm",
            )
        passes = [0] * 5
        valid = accepted = 0
        for j, name in enumerate(keys):
            y = y0 + rowh * j
            if ip == 0:
                code, shape, cn = dim(name)
                if j and dim(keys[j - 1])[0] != code:
                    c.line(36, y - 2, 420, y - 2, LIGHT)
                for x, s in [(37, code), (116, shape), (307, cn)]:
                    c.label(
                        x,
                        y + 24,
                        s,
                        20 if x != 116 else 19,
                        INK if x != 116 else SLATE,
                        x == 37,
                    )
            ref = source[r, name]
            test = source[a, name]
            valid_cell = int(test["failed"]) + int(ref["failed"]) == 0
            p = []
            for ik, key in enumerate(RATIOS):
                v = (
                    ratio(value(ref, key), value(test, key), key)
                    if valid_cell
                    else None
                )
                p.append(v)
                x = x0 + ik * step
                bg, fg = palette(v)
                c.rect(x, y, step - 5, rowh - 5, bg, 6)
                c.label(x + step / 2 - 3, y + 24, fmt(v, 1, True), 22, fg, True, "mm")
                passes[ik] += int(v is not None and v >= 95)
            accepted += all(v is not None and v >= 95 for v in p)
            valid += all(v is not None for v in p)
        y = y0 + rowh * 14 + 2
        c.line(x0, y, x0 + step * 5 - 6, y, "#b2c9cc", 1.2)
        for ik, count in enumerate(passes):
            c.label(
                x0 + ik * step + step / 2 - 2,
                y + 26,
                f"{count} / {valid}",
                20,
                TEAL if count == valid else INK,
                True,
                "mm",
            )
        txt = (
            f"{a}     {sum(passes)} / {valid * 5} "
            + ("项达线" if zh else "metrics")
            + f"    ·    {accepted} / {valid} "
            + ("个工况五项达线" if zh else "clear all five")
            + (
                (
                    f"   ·   {14 - valid} 项不评分"
                    if zh
                    else f"   ·   {14 - valid} unscored"
                )
                if valid < 14
                else ""
            )
        )
        c.label(x0 + 2, y + 72, txt, 21, INK, True)
        totals.append([a, *passes, accepted, valid])
    c.label(
        36, y + 27, "各项达线工况" if zh else "Cases at or above 95%", 19, INK, True
    )
    for i, (x, color, tag) in enumerate(
        [(38, TEAL, "≥100%"), (163, AMBER, "95–100%"), (310, RED, "<95%")]
    ):
        c.rect(x, y + 65, 14, 14, color, 3)
        c.label(x + 23, y + 72, tag, 18, color)
    c.line(36, y + 108, w - 36, y + 108)
    line(
        c,
        (
            "W6 和 W7 使用本轮冻结的公开 ShareGPT 输入。每端 TP1，D 经 NIXL 读取 P 的状态。横线表示有请求失败，整行不判定。"
            if zh
            else "W6 and W7 use a new public ShareGPT freeze. Each endpoint runs TP1. D reads the P state via NIXL. A dash marks a row with a failed request."
        ),
        y + 145,
    )
    c.save(dest / ("W1-W7-" + ("zh" if zh else "en") + ".png"))
    return totals


def deployment(root, dest, zh=True, subset=None):
    source, keys = corpus(root)
    assert len(keys) == 14 and all((a, k) in source for a in ARMS for k in keys)
    if not subset:
        assert all(source[a, k]["windows"] == "3" for a in ARMS for k in keys)
    width = 1830
    c = Canvas(width, 1168)
    c.label(
        36, 35, "02    /    #261     •     H100 SXM × 2     /     BF16", 19, TEAL, True
    )
    c.label(
        width - 36,
        35,
        "TP1 + TP1     /     16,384 blocks per GPU",
        18,
        SLATE,
        False,
        "rm",
    )
    c.label(
        36,
        88,
        "两张卡做分离还是跑两个独立实例"
        if zh
        else "Two GPUs, split service or two independent replicas?",
        36,
        INK,
        True,
    )
    line(
        c,
        subset
        or (
            "H 在两张卡间轮流分配请求，每次请求只使用其中一张卡。右侧比较分离部署相对 H 的达成率，超过 100% 表示分离占优。"
            if zh
            else "H routes alternating requests to two colocated replicas. On the right, ratios over 100% favor the split service at equal total concurrency."
        ),
        139,
    )
    pairs = [
        ("tps", "吞吐" if zh else "Output"),
        ("ttft_p95", "TTFT P95"),
        ("e2e_p95", "E2E P95"),
        ("gap1_p95", "首间隔 P95" if zh else "Gap P95"),
    ]
    y0 = 260
    rh = 52
    bw = 122
    s = 110
    c.label(36, 230, "负载 · 并发 / 请求" if zh else "Case · C / N", 18, SLATE, True)
    c.rect(245, 169, bw * 5 - 6, 37, BONE, 6)
    c.label(
        255,
        188,
        "各部署的实测吞吐   /   输出 tok/s"
        if zh
        else "Measured throughput  /  output tok/s",
        18,
        INK,
        True,
    )
    arms = ["A", "G", "S", "F", "H"]
    for i, a in enumerate(arms):
        c.label(245 + i * bw + bw / 2, 230, a, 19, INK, True, "mm")
    for i, (_, k) in enumerate(pairs):
        x = 888 + i * (s * 2 + 10)
        c.rect(x, 169, s * 2 - 5, 37, "#eaf4f3", 5)
        c.label(x + s - 3, 188, k, 18, TEAL, True, "mm")
        for j, a in enumerate(["G", "F"]):
            c.label(x + j * s + s / 2 - 3, 230, a + " / H", 17, SLATE, True, "mm")
    for j, name in enumerate(keys):
        y = y0 + j * rh
        code, shape, cn = dim(name)
        c.label(36, y + 24, code, 21, INK, True)
        c.label(112, y + 24, cn, 20, SLATE)
        if j and dim(keys[j - 1])[0] != code:
            c.line(36, y - 2, 867, y - 2, LIGHT)
        ok = all(int(source[a, name]["failed"]) == 0 for a in arms)
        vals = [value(source[a, name], "tps") for a in arms]
        for i, (a, val) in enumerate(zip(arms, vals)):
            x = 245 + i * bw
            high = ok and max(vals) == val
            c.rect(x, y, bw - 5, rh - 5, "#deebee" if high else BONE, 5)
            c.label(
                x + bw / 2 - 3,
                y + 23,
                fmt(val, 1) if not int(source[a, name]["failed"]) else "—",
                20,
                INK if high else SLATE,
                high,
                "mm",
            )
        for i, (k, _) in enumerate(pairs):
            for wi, a in enumerate(["G", "F"]):
                v = (
                    ratio(value(source["H", name], k), value(source[a, name], k), k)
                    if int(source["H", name]["failed"]) + int(source[a, name]["failed"])
                    == 0
                    else None
                )
                x = 888 + i * (s * 2 + 10) + wi * s
                bg, fg = palette(v)
                c.rect(x, y, s - 5, rh - 5, bg, 5)
                c.label(
                    x + s / 2 - 3,
                    y + 23,
                    fmt(v, 1, True),
                    19,
                    fg,
                    True,
                    "mm",
                    maxw=s - 12,
                )
    c.line(36, 1016, width - 36, 1016)
    line(
        c,
        "A、S 为原生 vLLM 密集与稀疏捕获。G、F 为 RLT 精确回放与双端补齐。H 为双 RLT 单卡实例。左侧加粗显示各工况最高吞吐。"
        if zh
        else "A and S use native dense and sparse capture. G and F use RLT exact and padded replay. H runs two RLT replicas. Bold marks the best throughput per case.",
        1053,
    )
    line(
        c,
        "首间隔是前两个输出 token 在客户端的到达时差。分离部署的该项含转发、排队、状态传输和 D 的首步执行。时延列以 H 除以 G 或 F。"
        if zh
        else "Gap is the observed interval between the first two tokens. It includes routing, queuing, state transfer and the first D step. Latency ratios use H / split.",
        1094,
    )
    line(
        c,
        "横线表示至少一个窗口有失败请求。保留原始数据，等卡数对照不计入原生 95% 判定。"
        if zh
        else "Dashes mark cases with failed requests. I keep the equal-GPU comparison separate from the 95% native reference.",
        1134,
    )
    c.save(dest / ("DEPLOYMENT-" + ("zh" if zh else "en") + ".png"))


def build(p, d):
    outputs = []
    for zh in (True, False):
        outputs.append(scores(p, d, zh))
        deployment(p, d, zh)
    assert outputs[0] == outputs[1]
    print(outputs[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.root, a.dest)
