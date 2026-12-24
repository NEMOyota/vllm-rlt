"""Account for mean E2E differences along the actual token stream, without subtracting quantiles."""

from collections import defaultdict
from pathlib import Path
from math import isclose
import argparse
from reduce import table
from art import Canvas, INK, SLATE, TEAL, LIGHT, BONE, blend
from wplot import rows, dim, corpus

D = (
    "delta_ttft",
    "delta_gap",
    "delta_later_time",
    "delta_output_length_time",
    "delta_e2e",
)
PAIRS = [("A", "G"), ("S", "F")]


def ledger(root):
    cover = defaultdict(list)
    data = defaultdict(list)
    for r in rows(root / "duration-coverage.csv"):
        cover[r["reference"], r["arm"], r["case"]].append(r)
    for r in rows(root / "duration-components.csv"):
        data[r["reference"], r["arm"], r["case"], r["subset"]].append(r)
    out = []
    for (a, b, case), rows0 in cover.items():
        assert sorted(int(q["round"]) for q in rows0) == [1, 2, 3]
        for s, key in [("observed", "matched"), ("same_tokens", "identical_output")]:
            r0 = data[a, b, case, s]
            n = sum(int(q[key]) for q in rows0)
            assert n == sum(int(q["pairs"]) for q in r0)
            v = dict(
                reference=a,
                arm=b,
                case=case,
                subset=s,
                complete=all(int(r["excluded_failed"]) == 0 for r in rows0),
                available=n,
                offered=sum(int(r["offered"]) for r in rows0),
            )
            for k in D:
                v[k] = sum(int(r["pairs"]) * float(r[k]) for r in r0) / n if n else None
            if n:
                assert isclose(sum(v[k] for k in D[:-1]), v[D[-1]], abs_tol=1e-6)
            out.append(v)
    table(root / "mean-latency-deltas.csv", out)
    return {
        (r["reference"], r["arm"], r["case"]): r
        for r in out
        if r["subset"] == "observed"
    }


def plot(src, dest, vals, zh):
    _, keys = corpus(src)
    assert len(keys) == 14
    p = Canvas(1720, 1102)

    def choose(c, e):
        return c if zh else e

    p.label(
        36, 38, "03   /   #261      ·      W1 – W7      /      1P1D", 19, TEAL, True
    )
    p.label(
        1684, 38, "H100 SXM × 2    /    TP1 + TP1    /    BF16", 18, SLATE, False, "rm"
    )
    p.label(
        36,
        98,
        choose(
            "比原生多花的时间，落在哪一步？",
            "Where does RLT spend the extra time per request?",
        ),
        36,
        INK,
        True,
    )
    p.label(
        36,
        154,
        choose(
            "单位为 ms。逐请求对齐三轮样本后取平均，正数表示 RLT 较慢。前四列之和为 E2E 差值。",
            "Mean paired deltas in ms across three rounds. Positive values mean RLT took longer. The first four columns add up to the E2E change.",
        ),
        21,
        SLATE,
    )
    p.label(36, 234, choose("负载", "Case"), 19, SLATE, True)
    p.label(112, 234, choose("并发 / 请求", "C / N"), 19, SLATE, True)
    heads = [
        choose("首 token", "TTFT"),
        choose("首间隔", "First gap"),
        choose("后续生成", "Later rate"),
        choose("长度变化", "Length"),
        "E2E",
    ]
    for j, (a, b) in enumerate(PAIRS):
        x0 = 247 + 727 * j
        p.rect(x0, 185, 710, 32, "#eaf5f3", 4)
        p.label(
            x0 + 12,
            201,
            b
            + " − "
            + a
            + "    "
            + (
                choose("密集捕获", "Dense captures")
                if not j
                else choose("稀疏捕获", "Sparse captures")
            ),
            18,
            TEAL,
            True,
        )
        for i, t in enumerate(heads):
            p.label(x0 + 71 + 142 * i, 239, t, 19, SLATE, True, "mm")
        for y, k in enumerate(keys):
            r = vals[a, b, k]
            code, _, cn = dim(k)
            top = 261 + y * 49
            if not j:
                if y and dim(keys[y - 1])[0] != code:
                    p.line(36, top - 3, 230, top - 3, LIGHT)
                p.label(36, top + 21, code, 20, INK, True)
                p.label(112, top + 21, cn, 20, SLATE)
            for i, col in enumerate(D):
                v = r[col] if r["complete"] else None
                s = "—"
                color = SLATE
                bg = BONE
                if v is not None:
                    s = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
                    color = (
                        INK
                        if i == 4
                        else "#a43116"
                        if v > 0.05
                        else TEAL
                        if v < -0.05
                        else SLATE
                    )
                    bg = blend(
                        "#f5f8f9",
                        "#bdd5e8" if i == 4 else "#ecbaa8" if v >= 0 else "#a2dcd2",
                        min(abs(v) / 220, 1) ** 0.6,
                    )
                p.rect(x0 + 142 * i, top, 138, 44, bg, 5)
                p.label(x0 + 142 * i + 69, top + 22, s, 22, color, True, "mm")
    p.line(36, 962, 1682, 962, "#cbdcdf")
    foot = [
        choose(
            "首间隔从收到首 token 计到收到第二个 token，包含转发、排队、NIXL 读取和 D 首步。后续生成项按两侧平均剩余长度折算。",
            "The first gap includes forwarding, queueing, NIXL and the first D step. The later rate term uses the mean remaining length of each pair.",
        ),
        choose(
            "长度变化项按两侧平均后续单 token 时长折算。缺少首间隔或输出不足 3 个 token 的配对不参与分解。失败工况整行留空。",
            "The length term uses the mean later time per token. Pairs need a visible first gap and at least three tokens. Rows with a failure are blank.",
        ),
        choose(
            "这是客户端耗时分解。每个工况的 95% 判定仍使用三个窗口的中位数，见主热力图。",
            "These are client timings. The 95% comparisons in the primary heatmap use the median of three windows.",
        ),
    ]
    for i, s in enumerate(foot):
        p.label(36, 992 + 36 * i, s, 19, SLATE, maxw=1640)
    p.save(dest / ("LATENCY-" + ("zh" if zh else "en") + ".png"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("summary", type=Path)
    a.add_argument("dest", type=Path)
    args = a.parse_args()
    vals = ledger(args.summary)
    for zh in (True, False):
        plot(args.summary, args.dest, vals, zh)
