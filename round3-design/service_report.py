"""Summarize a single service_case JSONL. Keep failed requests in the denominator."""
import argparse
import json
from pathlib import Path

import numpy as np


def quantiles(values):
    if not values:
        return dict(n=0)
    result = np.quantile(values, [.50, .95, .99])
    return dict(n=len(values), p50=float(result[0]), p95=float(result[1]), p99=float(result[2]))


def summarize(path):
    with path.open(encoding="utf8") as f:
        plan = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    if plan["kind"] != "plan" or not rows or rows[-1]["kind"] != "end":
        raise ValueError("incomplete run")
    end = rows.pop()
    planned = plan["requests"]
    if (len(planned) != len(rows) or len(rows) != end["planned"]
            or sorted(r["index"] for r in rows) != list(range(len(planned)))):
        raise ValueError("missing or duplicate request")
    ok = [r for r in rows if r["ok"]]
    failed = len(rows)-len(ok)
    if failed != end["failed"]:
        raise ValueError("failure count mismatch")
    wall = max(r["complete_s"] for r in rows)
    if wall <= 0:
        raise ValueError("measurement window is below clock resolution")
    def dispatch_delay(r):
        return r["launch_s"]-r["arrival_s"] if plan["mode"] == "open" else 0
    return dict(arm=plan["arm"], mode=plan["mode"], planned=len(rows), completed=len(ok),
                failures=failed, failure_fraction=failed/len(rows), window_s=wall,
                completed_requests_s=len(ok)/wall,
                completed_output_tokens_s=sum(len(r["tokens"]) for r in ok)/wall,
                partial_tokens_on_failed_requests="unknown" if failed else 0,
                ttft_s=quantiles([r["ttft"]+dispatch_delay(r) for r in ok]),
                e2e_completed_s=quantiles([r["service_e2e_s"]+dispatch_delay(r) for r in ok]),
                tpot_s=quantiles([r["tpot"] for r in ok if len(r["tokens"]) > 1]),
                itl_s=quantiles([v for r in ok for v in r["itl"]]),
                first_p_to_first_d_s=quantiles([r["first_p_to_first_d_s"] for r in ok
                                                if r["first_p_to_first_d_s"] is not None]),
                open_arrival_to_launch_s=(quantiles([dispatch_delay(r) for r in rows])
                                          if plan["mode"] == "open" else None),
                request_p99_exploratory=len(ok) < 1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    for path in ap.parse_args().files:
        print(json.dumps(dict(file=str(path), **summarize(path))))
