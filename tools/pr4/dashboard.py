"""Render an offline bilingual comparison and deterministic PNG panels."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from aggregate import C8, FAIR, PRIMARY, REV, ROOT, SCHED, W, load

HERE = Path(__file__).resolve().parent


def convert(v):
    try:
        if not v:
            return None
        return float(v)
    except ValueError:
        return v


def typed(data):
    return {k: convert(v) for k, v in data.items()}


def summarize(folder):
    ref = folder / "verification.json"
    validation = json.loads(ref.read_text())
    assert validation["windows"] == 330 and validation["observations"] == 48
    raw = load(folder / "windows.csv")
    summary = load(folder / "medians.csv")

    def triple(r):
        return "/".join(r[k] for k in ("phase", "workload", "arm"))

    med = {triple(r): typed(r) for r in summary}
    win = defaultdict(list)
    for r in sorted(raw, key=lambda x: int(x["rep"])):
        win[triple(r)].append(typed(r))
    assert len(med) == len(win) == 110 and all(len(v) == 3 for v in win.values())
    outputs = defaultdict(Counter)
    for x in load(folder / "pairs.csv"):
        if x["workload"] not in W:
            continue
        key = "/".join(x[k] for k in ("workload", "ref", "arm"))
        outputs[key].update(n=int(x["n"]), d=int(x["different"]), l=0)
    for x in load(folder / "differences.csv"):
        if x["workload"] not in W:
            continue
        key = "/".join(x[k] for k in ("workload", "ref", "arm"))
        outputs[key]["l"] += int(x["ref_len"] != x["len"])
    assert len(outputs) == 42
    diag = load(folder / "efficiency.csv")
    dec = {
        triple(r): r
        for r in load(folder / "stage-counts.csv")
        if r["source"] == "per_rank_forward"
        and r["op"] == "core"
        and r["mix"] == "decode"
    }
    assert set(dec) == {triple(r) for r in diag}
    for r in diag:
        f = dec[triple(r)]
        assert math.isclose(
            float(r["decode_core_width"]), int(f["useful_rows"]) / int(f["count"])
        )
    efficiency = []
    for phase in ["audit", "audit-tight"]:
        for arm in SCHED:
            group = [x for x in diag if x["phase"] == phase and x["arm"] == arm]
            assert len(group) == 6
            item = {
                k: sum(int(r[k]) for r in group)
                for k in [
                    "prelude",
                    "core",
                    "coda",
                    "empty",
                    "physical_per_rank",
                    "early",
                    "rf_contested",
                    "rf_reordered",
                    "shared",
                    "preempted",
                    "resumed",
                    "released",
                ]
            }
            item.update(
                blocks=int(group[0]["blocks"]),
                arm=arm,
                width=sum(int(dec[triple(r)]["useful_rows"]) for r in group)
                / sum(int(dec[triple(r)]["count"]) for r in group),
                wait_max=max(int(r["wait_max"]) for r in group),
            )
            efficiency.append(item)
    scenarios = [
        (p, t)
        for p in ["main", "tight", "reverse"]
        for t in (REV if p == "reverse" else FAIR)
    ]
    return dict(
        tests=W,
        c8=C8,
        fair=scenarios,
        breaks=[W[i] for i in [2, 3, 7, 8, 10, 12]],
        primary=PRIMARY,
        med=med,
        win=win,
        gates=json.loads((folder / "gates.json").read_text()),
        eff=efficiency,
        outputs=outputs,
        devices=[typed(x) for x in load(folder / "devices.csv")],
    )


def dashboard(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (HERE / "review.html").read_text()
    assert template.count("__DATA__") == 1
    out.write_text(template.replace("__DATA__", body))


def capture(html, images, langs=("en", "zh"), executable=None):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=executable, headless=True, args=["--disable-gpu"]
        )
        page = browser.new_page(
            viewport={"width": 1580, "height": 1640}, device_scale_factor=1.12
        )
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_default_timeout(5000)
        page.route("https://**", lambda r: r.abort())
        page.route("http://**", lambda r: r.abort())
        page.set_content(html.read_text())
        assert not errors, errors
        page.evaluate("document.fonts.ready")
        for lang in langs:
            for view, rows in [
                ("native", 14),
                ("delta", 14),
                ("c8", 18),
                ("fair", 14),
                ("flow", 14),
                ("scheduler", 8),
                ("outputs", 14),
                ("memory", 13),
            ]:
                page.evaluate(
                    "([v,l])=>{lang=l;shown=v;custom=v==='flow'?'short':'scheduling';arm='G2';mode='ratio';render()}",
                    [view, lang],
                )
                assert not errors, errors
                assert page.locator("#grid tbody tr").count() == rows, view
                assert not any(
                    word in page.locator("#paper").inner_text()
                    for word in ("NaN", "undefined", "Infinity", "null")
                )
                gap = page.evaluate(
                    "document.querySelector('.scroll').scrollWidth-document.querySelector('.scroll').clientWidth"
                )
                assert gap <= 1, (view, lang, "overflow", gap)
                name = images / lang / (view + ".png")
                name.parent.mkdir(parents=True, exist_ok=True)
                page.locator("#paper").screenshot(path=name, animations="disabled")
                if page.locator("td[data]").count():
                    page.locator("td[data]").first.click()
                    assert page.locator("#details tbody tr").count() == 2
                    page.evaluate("scrollTo(0,0)")
            for menu, options in [
                ("native", ["raw", "baseline", "ratio"]),
                ("fair", ["decode", "speed"]),
                ("flow", ["long"]),
                ("delta", ["A", "F", "G2"]),
            ]:
                page.locator('button[data-view="' + menu + '"]').click()
                for opt in options:
                    page.locator("nav select").select_option(opt)
                    assert "NaN" not in page.locator("#paper").inner_text()
                    if menu == "native" and opt == "baseline":
                        page.locator("#paper").screenshot(
                            path=images / lang / "native-baseline.png"
                        )
            page.locator("#lang").click()
            assert not errors, errors
        browser.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, default=HERE.parents[1] / "charts/pr4")
    cli.add_argument(
        "--chrome", help="Local Chromium executable. Omit to create HTML only."
    )
    a = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    path = a.out / "study-03.html"
    dashboard(summarize(a.data), path)
    if a.chrome:
        capture(path, a.out, executable=a.chrome)
    print(path)
