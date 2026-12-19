"""Regenerate the offline panel. Use --png with Chromium and Playwright to export charts."""

from pathlib import Path
import csv
import json
import shutil
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
charts = ROOT / "charts"
windows = defaultdict(list)
with (ROOT / "data/tp2/windows.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["workload"] not in ("L65", "L72"):
            windows["/".join(row[k] for k in ("phase", "arm", "workload"))].append(row)
keys = (
    "output_tps ttft_p50_ms ttft_p95_ms tpot_p50_ms tpot_p95_ms itl_p50_ms itl_p95_ms itl_p99_ms "
    "e2e_p95_ms short_ttft_p95_ms short_firstgap95 short_early95 short_t895 long_e2e_p95_ms long_tpot_p95_ms"
).split()
series = {}
for entry, runs in windows.items():
    runs.sort(key=lambda row: int(row["rep"]))
    assert [int(row["rep"]) for row in runs] == [0, 1, 2]
    series[entry] = {
        "total": sum(int(row["requests"]) for row in runs),
        "valid": sum(int(row["itl_requests"]) for row in runs),
        "vals": [[float(row[m]) if row[m] else None for row in runs] for m in keys],
    }
path = charts / "tp2.html"
s = Path(__file__).with_name("panel.html").read_text()
data = json.dumps(series, separators=(",", ":"), allow_nan=False)
path.write_text(s.replace("DATA_HERE", data))


def render_charts():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=shutil.which("chromium") or shutil.which("google-chrome"),
            args=["--disable-gpu", "--disable-dev-shm-usage"],
        )
        page = browser.new_page(
            viewport={"width": 1250, "height": 1280},
            device_scale_factor=1.5,
            color_scheme="light",
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content(path.read_text())
        page.evaluate("document.fonts.ready")
        page.add_style_tag(
            content="td button:hover,td button[aria-pressed=true]{box-shadow:none}"
        )

        def save(name):
            assert page.locator(".viz").evaluate("e=>e.scrollWidth<=e.clientWidth+1"), (
                name
            )
            assert page.locator("tbody tr").count() >= 5
            text = page.locator("tbody").inner_text()
            assert not any(
                s in text for s in ("65/4", "72/4", "NaN", "Infinity", "undefined")
            )
            page.locator("#panel").screenshot(path=str(charts / (name + ".png")))
            page.locator("td button").last.click()
            assert page.locator("#detail .bar").count() == 6

        for i, name in enumerate(("01-independent", "02-cumulative", "03-native")):
            page.locator(f'[data-tab="{i}"]').click()
            save(name)
        page.locator("#phase").select_option("reverse")
        save("04-reverse")
        for lang in ("en", "zh"):
            page.locator("#lang").select_option(lang)
            for phase in ("main", "reverse", "tight"):
                page.locator("#phase").select_option(phase)
                for i in (0, 1, 2):
                    link = page.locator(f'[data-tab="{i}"]')
                    for metric in (
                        "summary",
                        "queue",
                        *(str(k) for k in range(len(keys))),
                    ):
                        page.locator("#metric").select_option(metric)
                        if link.is_disabled():
                            continue
                        link.click()
                        assert page.locator("#grid td button").count(), (
                            lang,
                            phase,
                            i,
                            metric,
                        )
        page.set_viewport_size({"width": 375, "height": 760})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        print(
            "Rendered four panels. Verified language, phase, comparison, metric and drill-down controls."
        )
        browser.close()


if "--png" in sys.argv:
    render_charts()
