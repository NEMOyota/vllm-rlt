"""Compare sampled logits on equal histories. Always keep the observed graph route."""

from pathlib import Path
import argparse
import json
from collections import Counter
from reduce import table, read, lines, dump


def routes(rows):
    return {
        k: v
        for k, v in rows.get("counts", {}).items()
        if k.startswith(("native/", "native_pw/", "replay/"))
    }


def extract(path):
    windows = [
        r for r in lines(path / "diagnostic.jsonl") if r["key"].startswith("match")
    ]
    found = {}
    verdicts = list(lines(path / "correctness.jsonl"))
    assert len(windows) == 2 * len(verdicts) and len(verdicts) == 8
    for i, r in enumerate(verdicts):
        key = r["case"]
        pf = "forced-" if r["force"] is not None else ""
        ref = read(path / (pf + "ref-" + key + ".json"))["P"]
        legs = read(path / (pf + "pd-" + key + ".json"))
        n = int(key[5:])
        nt = (n + 511) // 512
        out = []
        for ix, (name, records) in enumerate(
            [("local", [ref]), ("split", [legs["P"], legs["D"]])]
        ):
            hit = windows[i * 2 + ix]
            assert hit["key"] == key and bool(hit["local"]) == (not ix)
            ids = hit["requests"][0]["ids"]
            assert len(ids) == 8
            if r["force"] is not None:
                assert ids == [r["force"]] * len(ids)
            samples = sum((t["samples"] for t in records), [])
            top = sum((t["top2"] for t in records), [])
            # Final prefill sample produces token 0. A D visit generates 1 through 7.
            assert len(samples) == len(top) == nt + len(ids) - 1
            assert (
                len(legs["P"]["samples"]) == nt
                and len(legs["D"]["samples"]) == len(ids) - 1
            )
            assert all(
                x[0] == "torch.float32" and x[1][0] == 1 and len(x[2]) == 64
                for x in samples
            )
            out.append(
                dict(
                    path=name,
                    ids=ids,
                    samples=samples,
                    top=top,
                    routes=[routes(q) for q in records],
                )
            )
        found[(n, r["force"])] = out
    assert len(found) == 8
    return found


def compare(root, dest):
    arms = {
        a: extract(root / ("audit" + a))
        for a in "AGFS"
        if (root / ("audit" + a) / "complete.json").is_file()
    }
    stats = []
    details = []
    summary = {}
    comparisons = [(a, 0, a, 1) for a in arms] + [
        (a, 1, b, 1)
        for a, b in [("A", "G"), ("S", "F"), ("G", "F"), ("A", "S")]
        if a in arms and b in arms
    ]
    for a, ar, b, br in comparisons:
        uid = a + ("-local" if ar == 0 else "-pd") + " " + b + "-pd"
        ct = Counter()
        for (length, force), items in arms[a].items():
            before, after = items[ar], arms[b][length, force][br]
            n = (length + 511) // 512
            step_diffs = []
            for i, (u, v) in enumerate(
                zip(before["samples"], after["samples"], strict=True)
            ):
                pos = i + 1 - n
                history = before["ids"][: max(0, pos)] == after["ids"][: max(0, pos)]
                mark = "nonfinal chunk" if pos < 0 else ("P" if pos == 0 else "D")
                z, t = before["top"][i], after["top"][i]
                assert u[:2] == v[:2] and len(z[0]) == len(t[0]) == 1
                if history and u[2] != v[2]:
                    step_diffs.append(pos)
                if pos >= 0:
                    ct["output_calls"] += 1
                    if history:
                        ct["equal_history_calls"] += 1
                        ct["same_hash"] += u[2] == v[2]
                        ct["same_top1"] += z[0][0][0] == t[0][0][0]
                details.append(
                    dict(
                        pair=uid,
                        prompt=length,
                        forced=force,
                        call=i,
                        generated_step=pos if pos >= 0 else None,
                        segment=mark,
                        same_history=history,
                        hash_equal=u == v,
                        ref_hash=u[2],
                        test_hash=v[2],
                        ref_top=z[0][0][0],
                        test_top=t[0][0][0],
                        ref_top_value=z[1][0][0],
                        test_top_value=t[1][0][0],
                        ref_margin=z[1][0][0] - z[1][0][1],
                        test_margin=t[1][0][0] - t[1][0][1],
                    )
                )
            eq = before["ids"] == after["ids"]
            ct["pairs"] += 1
            ct["same_tokens"] += eq
            ct["same_logits_all"] += before["samples"] == after["samples"]
            ct["first_on_D_step_1"] += step_diffs[:1] == [1]
            stats.append(
                dict(
                    pair=uid,
                    prompt=length,
                    forced=force,
                    token_match=eq,
                    all_hashes_equal=before["samples"] == after["samples"],
                    first_changed_position_equal_history=step_diffs[0]
                    if step_diffs
                    else None,
                    ref_graph_calls=json.dumps(before["routes"], sort_keys=True),
                    test_graph_calls=json.dumps(after["routes"], sort_keys=True),
                )
            )
        summary[uid] = dict(ct)
    table(dest / "matched-routes.csv", stats)
    table(dest / "matched-positions.csv", details)
    dump(dest / "matched-summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    compare(args.runs, args.dest)
