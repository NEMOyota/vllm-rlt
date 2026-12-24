"""Reconcile page bytes, active per-pass owner data and the NIXL counters on this checkpoint.

Widths and reaches are recovered from the audited endpoints. No measurement is
substituted with a model estimate. A geometry mismatch stops the calculation.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from reduce import table, dump


def csvrows(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def infer(audit, arm):
    observations = [
        r
        for r in csvrows(audit / "owner-digests.csv")
        if r["arm"] == arm and r["probe"].startswith("pd-match")
    ]
    assert observations
    by = defaultdict(list)
    for r in observations:
        assert r["fields"] == r["pages"] == r["effective"] == "True"
        by[r["name"]].append(r)
    owners = Counter()
    for name, rows in by.items():
        rows.sort(key=lambda r: int(r["zone_end"]))
        assert len(rows) == 6 and len(set(r["zone_end"] for r in rows)) == 6
        streams = int(rows[0]["streams"])
        w = {
            int(r["active_bytes"]) // (int(r["zone_end"]) - int(r["zone_start"]))
            for r in rows
        }
        assert len(w) == 1
        w = w.pop()
        reach = max(int(r["zone_end"]) - int(r["zone_start"]) for r in rows)
        if all(int(r["zone_start"]) == 0 for r in rows):
            reach = 0
        for r in rows:
            span = int(r["zone_end"]) - int(r["zone_start"])
            assert (not reach or span == min(reach, int(r["zone_end"]))) and int(
                r["active_bytes"]
            ) == w * span
        owners[streams, reach, w] += 1
    assert sum(owners.values()) == 96
    return owners


def reconcile_cost(summary, audit, layout):
    roles = json.loads(layout.read_bytes())
    for k in ("groups", "reach"):
        assert roles["P"][k] == roles["D"][k]
    p = roles["P"]
    groups = Counter()
    for (size, b, per), reach in zip(p["groups"], p["reach"], strict=True):
        groups[reach, size, b, per] += 1
    meta = []
    owners = infer(audit, "G")
    if any(r["arm"] == "F" for r in csvrows(audit / "owner-digests.csv")):
        assert owners == infer(audit, "F")
    for (reach, size, b, per), n in groups.items():
        ((streams, _, w),) = [k for k in owners if k[1] == reach]
        assert n * per == owners[streams, reach, w]
        meta.append(
            dict(
                type="Short Conv"
                if streams == 4
                else "Sliding Attention"
                if reach
                else "Full Attention",
                groups=n,
                owners=n * per,
                page_tokens=size,
                reach=reach,
                group_bytes=b,
                active_bytes_per_token_per_owner=w,
            )
        )
    table(summary / "layout.csv", meta)

    def cost(length):
        total = Counter()
        for m in meta:
            n = m["groups"]
            i = max(0, length - m["reach"]) if m["reach"] else 0
            q = m["page_tokens"]
            count = (math.ceil(length / q) - i // q) * n
            tag = "conv" if m["type"] == "Short Conv" else "attn"
            total[tag + "_active"] += (
                (length - i) * m["owners"] * m["active_bytes_per_token_per_owner"]
            )
            total[tag + "_physical"] += m["group_bytes"] * count
            total[tag + "_pages"] += count
        total.update(
            active=total["conv_active"] + total["attn_active"],
            physical=total["conv_physical"] + total["attn_physical"],
        )
        return total

    panel = []
    for s in csvrows(audit / "state-check.csv"):
        if s["native"] == "True":
            continue
        rec = cost(int(s["prompt"]))
        for x, y in [
            ("active", "active_bytes"),
            ("physical", "sent_page_bytes"),
            ("conv_active", "conv_active_bytes"),
            ("conv_physical", "conv_page_bytes"),
        ]:
            assert rec[x] == int(s[y])
        panel.append(
            dict(
                arm=s["arm"],
                prompt=s["prompt"],
                force=s["force"],
                **rec,
                wire_mib=rec["physical"] / 2**20,
                live_mib=rec["active"] / 2**20,
                ratio=rec["physical"] / rec["active"],
                slack_mib=(rec["physical"] - rec["active"]) / 2**20,
            )
        )
    table(summary / "layout-anchors.csv", panel)
    reads = {
        (r["arm"], r["key"]): r
        for r in csvrows(summary / "transfers.csv")
        if r["selected"] == "True" and r["split"] == "True"
    }
    costs = defaultdict(Counter)
    token_lens = defaultdict(Counter)
    for r in csvrows(summary / "requests.csv"):
        k = (r["arm"], r["key"])
        if k not in reads or r["status"] != "PASS":
            continue
        if not r["post_delay"]:
            continue
        length = int(r["prompt_len"])
        costs[k].update(cost(length))
        costs[k]["requests"] += 1
        if r["case"].startswith("W"):
            token_lens[r["arm"], r["case"]][length] += 1
    detail = []
    totals = defaultdict(Counter)
    for k, s in reads.items():
        c = costs[k]
        a, name = k
        valid = c["requests"] == int(s["handoffs"]) and c["physical"] == float(
            s["actual_bytes"]
        )
        detail.append(
            dict(
                arm=a,
                key=name,
                match=valid,
                expected_bytes=c["physical"],
                measured_bytes=s["actual_bytes"],
                **c,
            )
        )
        if name.startswith("W") and valid:
            totals[a, s["case"]].update(c)
    table(summary / "layout-reconciliation.csv", detail)
    out = []
    for (arm, case), cs in totals.items():
        n = cs["requests"]
        h = token_lens[arm, case]
        out.append(
            dict(
                arm=arm,
                case=case,
                **cs,
                active_mib_per_req=cs["active"] / n / 2**20,
                wire_mib_per_req=cs["physical"] / n / 2**20,
                conv_mib_per_req=cs["conv_physical"] / n / 2**20,
                extra_pct_of_wire=(1 - cs["active"] / cs["physical"]) * 100,
                conv_share_of_slack_pct=100
                * (cs["conv_physical"] - cs["conv_active"])
                / (cs["physical"] - cs["active"]),
                unique_lengths=len(h),
                non_aligned_tail_requests=sum(
                    count for k, count in h.items() if k % 512 not in (0, 128, 256, 384)
                ),
            )
        )
    table(summary / "layout-cost.csv", out)
    r = dict(
        anchors=len(panel),
        checks=len(detail),
        matched=sum(t["match"] for t in detail),
        W_requests=sum(row["requests"] for row in out),
        wire_bytes=sum(row["physical"] for row in out),
        live_bytes=sum(row["active"] for row in out),
    )
    dump(summary / "layout-validation.json", r)
    print(r)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("layout", type=Path)
    a = p.parse_args()
    reconcile_cost(a.summary, a.audit, a.layout)
