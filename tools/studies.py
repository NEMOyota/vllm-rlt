"""Generate the self-contained report. --png exports the English plates to charts.
--zh-dir DIR additionally writes Chinese plates outside the repository.
"""

import argparse
import json
from pathlib import Path
import shutil

from compare import COLUMNS, PRIMARY, QUEUE, PROBES, build

HERE = Path(__file__).resolve().parent
CHARTS = HERE.parent / "charts"


def make_html():
    cells = {}
    for group, records in build().items():
        cells["/".join(group)] = dict(
            total=sum(int(x["requests"]) for x in records),
            itl=sum(int(x["itl_requests"]) for x in records),
            values=[[float(x[k]) if x[k] else None for x in records] for k in COLUMNS],
        )
    template = (HERE / "studies.html").read_text()
    style = (HERE / "panel.html").read_text().split("<style>")[1].split("</style>")[0]
    payload = dict(cells=cells, metrics=COLUMNS, workloads=PRIMARY + QUEUE + PROBES)
    result = template.replace("BASE_CSS", style).replace(
        "EMBED", json.dumps(payload, separators=(",", ":"))
    )
    (CHARTS / "studies.html").write_text(result)
    return result


PANELS = [
    ("05-five-metrics", "joint/main", "gates", "scores", "serve"),
    ("06-both-studies", "cross", "overview", "scores", "serve"),
    ("07-lookahead", "pair/main", "overview", "actual", "serve"),
    ("08-fairness", "joint/main", "equity", "actual", "queue"),
    ("09-tight-kv", "joint/tight", "equity", "actual", "queue"),
    ("10-pair-queues", "pair/main", "equity", "actual", "queue"),
    ("11-pair-tight", "pair/tight", "equity", "actual", "queue"),
    ("12-tail", "joint/main", "tail", "scores", "serve"),
    ("13-pair-early", "pair/main", "continuity", "actual", "serve"),
    ("14-reverse-gates", "joint/reverse", "gates", "scores", "serve"),
    ("15-pair-gates", "pair/main", "gates", "scores", "serve"),
    ("16-reverse-fairness", "joint/reverse", "equity", "actual", "queue"),
]


def render(result, zh):
    from playwright.sync_api import sync_playwright

    if zh:
        zh.mkdir(parents=True, exist_ok=True)
        (zh / "H100-TP2.html").write_text(
            result.replace('<option value="zh">', '<option value="zh" selected>')
        )
    with sync_playwright() as pw:
        br = pw.chromium.launch(
            executable_path=shutil.which("chromium") or shutil.which("google-chrome"),
            args=["--disable-gpu", "--disable-dev-shm-usage"],
        )
        page = br.new_page(
            viewport={"width": 1340, "height": 1050},
            device_scale_factor=1.4,
            color_scheme="light",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content(result)
        page.evaluate("document.fonts.ready")
        page.add_style_tag(content="td button:hover{box-shadow:none}")
        for lang, out in [("en", CHARTS), ("zh", zh)]:
            if not out:
                continue
            page.select_option("#lang", lang)
            for file, v, fam, mode, scope in PANELS:
                page.evaluate(
                    """([v,f,m,s])=>{
                    $('view').value=v;$('family').value=f;$('mode').value=m;$('filter').value=s;draw()
                }""",
                    [v, fam, mode, scope],
                )
                body = page.locator("#grid").inner_text()
                assert not any(
                    x in body for x in ("65/4", "72/4", "NaN", "undefined", "Infinity")
                ), file
                assert page.locator(".viz").evaluate(
                    "e=>e.scrollWidth<=e.clientWidth+1"
                ), file
                assert page.locator("tbody tr").count() >= 10, file
                page.locator("#panel").screenshot(path=str(out / (file + ".png")))
                page.locator("td button").last.click()
                assert page.locator("article").count() >= 2, file
                print(lang, file, flush=True)
        page.evaluate("""()=>{
          for(const [v] of settings().view){
            $('view').value=v;
            $('filter').value="every";
            for(const m of metrics) {
              $('family').value=m;draw();
              if(!$('grid').querySelector('button')||/NaN|undefined|Infinity/.test($('grid').innerText))throw Error(v+m);
            }
          }
        }""")
        page.select_option("#view", "joint/main")
        page.select_option("#filter", "probes")
        page.select_option("#family", "ttft_p50_ms")
        assert page.locator("tbody tr").count() == 2
        page.set_viewport_size({"width": 375, "height": 790})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        if zh:
            page.close()
            page = br.new_page(
                viewport={"width": 1250, "height": 1200},
                device_scale_factor=1.4,
                color_scheme="light",
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content((CHARTS / "tp2.html").read_text())
            page.locator("#lang").select_option("zh")
            page.add_style_tag(
                content="td button:hover,td button[aria-pressed=true]{box-shadow:none}"
            )
            for i, name in enumerate(
                ["01-independent", "02-cumulative", "03-native", "04-reverse"]
            ):
                if i < 3:
                    page.locator(f'[data-tab="{i}"]').click()
                else:
                    page.locator("#phase").select_option("reverse")
                assert page.locator("#grid td button").count()
                assert page.locator(".viz").evaluate(
                    "e=>e.scrollWidth<=e.clientWidth+1"
                )
                page.locator("#panel").screenshot(path=str(zh / (name + ".png")))
            assert not errors, errors
        br.close()
        print(
            "All metric selectors, language panels, chart widths, details and mobile layout checked."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--zh-dir", type=Path)
    args = parser.parse_args()
    html = make_html()
    if args.png:
        render(html, args.zh_dir)
