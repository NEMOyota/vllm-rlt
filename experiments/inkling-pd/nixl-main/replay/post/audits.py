"""Validate handoff at the worker boundary. Analyze operator and guard events off device."""

from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from reduce import read, lines, table, dump


def payload(sig):
    dtype, dims, digest = sig
    assert len(digest) == 64 and dtype == "torch.bfloat16"
    return 2 * math.prod(dims)


def records(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    owners = []
    gates = []
    graph = []
    paths = []
    statuses = []
    logs = []
    cjson = []

    def small(d, v):
        return str(d.name).removeprefix("audit")

    for d in sorted(root.glob("*")):
        if (
            not (d.name.startswith("audit") or d.name == "lifecycle")
            or not (d / "effective.json").exists()
        ):
            continue
        arm = small(d, 0)
        device = read(d / "effective.json")
        native = device["D"]["runner"].startswith("vllm.")
        statuses.append(
            dict(
                arm=arm,
                complete=(d / "complete.json").exists(),
                error=(d / "failure.txt").exists(),
                precision=(d / "precision-before.json").exists(),
                prof_count=len(list(d.glob("profiles/*/*.trace.json.gz"))),
                native=native,
                controller=read(d / "version.json").get("controller_sha256"),
            )
        )
        if (d / "precision-before.json").exists():
            for r, pr in read(d / "precision-before.json").items():
                logs.append(
                    dict(
                        arm=arm,
                        role=r,
                        weight_numel=json.dumps(pr["params_numel"]),
                        cache_views=json.dumps(pr["cache_views"]),
                        activation_config=pr["activation_config"],
                        matmul=json.dumps(pr["matmul"]),
                        precision=pr["float32_precision"],
                        numa=str(pr["numa"]),
                        before_peak_gib=pr["peak_allocated_bytes"] / 2**30,
                        torch=pr["torch_version"],
                    )
                )
        for f in sorted(d.glob("*pd-*.json")):
            if not (f.name.startswith("pd-") or f.name.startswith("forced-pd-")):
                continue
            v = read(f)
            for role, leg in v.items():
                stat = leg.get("counts", {})
                for counter, num in stat.items():
                    if not counter.startswith(
                        (
                            "replay/",
                            "native/",
                            "native_pw/",
                            "step/",
                            "transfer_control",
                            "fallback",
                        )
                    ):
                        continue
                    graph.append(
                        dict(arm=arm, role=role, probe=f.stem, op=counter, n=num)
                    )
                guards = leg.get("row_guard", [])
                kinds = Counter()
                for row in guards:
                    live, width = row["n"], row["width"]
                    checks = row["checks"]
                    complete = all(
                        t in checks
                        for t in ["input_count", "physical", "requests", "logit_rows"]
                    )
                    if width > live:
                        complete &= all(
                            t in checks for t in ["mask", "zero_tokens", "zero_pos"]
                        )
                    label = (
                        row["op"],
                        row["depth"],
                        live,
                        width,
                        complete,
                        all(checks.values()),
                        checks.get("slots"),
                        row["live"][0] if row.get("live") else None,
                    )
                    kinds[label] += 1
                for (op, dep, n, w, valid, ok, slots, dtype), events in kinds.items():
                    gates.append(
                        dict(
                            arm=arm,
                            role=role,
                            probe=f.stem,
                            op=op,
                            depth=dep,
                            live=n,
                            physical=w,
                            dummy=w - n,
                            fields=valid,
                            checks=ok,
                            slot_guard=slots,
                            visits=events,
                            hidden=dtype,
                        )
                    )
                for sample in leg.get("nixl_stats", []):
                    for i, time in enumerate(sample["transfer_duration"]):
                        paths.append(
                            dict(
                                arm=arm,
                                role=role,
                                probe=f.stem,
                                ms=time * 1e3,
                                post_ms=sample["post_duration"][i] * 1e3,
                                nbytes=sample["bytes_transferred"][i],
                                descriptors=sample["num_descriptors"][i],
                            )
                        )
        if not (d / "correctness.jsonl").exists():
            continue
        for item in lines(d / "correctness.jsonl"):
            key = item["case"]
            force = item["force"]
            pf = "forced-" if force is not None else ""
            srcfile = d / (pf + "pd-" + key + ".json")
            reference = read(d / (pf + "ref-" + key + ".json"))["P"]
            x = read(srcfile)
            p = x["P"]
            y = x["D"]
            sa = reference["samples"]
            sb = p["samples"] + y["samples"]
            assert len(sa) == item["ref_logits"] and len(sb) == item["pd_logits"]
            assert item["all_logits"] == bool(sa and sa == sb)

            def geoq(z):
                return [(a[0], a[2]) for a in z["steps"] if a[0] == "prelude"]

            prefix = [e for e in geoq(reference) if e[1][0][3]]
            prematch = len(geoq(p)) > 0 and prefix == geoq(p)
            nr = int(key.removeprefix("match"))
            # In a chunked prefill, non-final chunks may have placeholder logits.
            for i in range(max(len(sa), len(sb))):
                a = sa[i] if i < len(sa) else None
                b = sb[i] if i < len(sb) else None
                cjson.append(
                    dict(
                        arm=arm,
                        probe=srcfile.stem,
                        step=i,
                        destination="P" if i < len(p["samples"]) else "D",
                        equivalent=a == b,
                        ref=a,
                        split=b,
                    )
                )
            verdict = dict(
                arm=arm,
                prompt=nr,
                force=force,
                output_match=item["tokens"],
                logits=item["all_logits"],
                equal_samples=item["matched_logits"],
                reference_samples=len(sa),
                split_samples=len(sb),
                first_logit_diff=next(
                    (i for i, (a, b) in enumerate(zip(sa, sb)) if a != b), None
                ),
                matched_p_frontier=prematch if not native else None,
                native=native,
                source=srcfile.name,
                full_sample_dtype=sa[0][0] if sa else None,
                hidden_dtype=";".join(
                    sorted(
                        set(
                            p.get("logits_input_dtype", [])
                            + y.get("logits_input_dtype", [])
                        )
                    )
                ),
            )
            if not native:
                s = p["transfers"][0]
                t = y["transfers"][0]
                assert s["length"] == t["length"] == nr
                names = sorted(s["fields"])
                assert len(names) == 96 and set(names) == set(t["fields"])
                assert s["zones"] == t["zones"]
                assert len(s["blocks"]) == len(t["targets"]) == len(t["blocks"]) == 12
                nbytes = logical = conv_live = conv_total = 0
                for name in names:
                    active = s["active"][name]
                    n = sum(payload(a) for a in active)
                    size = payload(s["sent_pages"][name])
                    logical += n
                    nbytes += size
                    if name in s["conv"]:
                        assert len(active) == 4
                        conv_total += size
                        conv_live += n
                    equal = [
                        a == b for a, b in zip(active, t["active"][name], strict=True)
                    ]
                    owners.append(
                        dict(
                            arm=arm,
                            probe=srcfile.stem,
                            name=name,
                            zone_start=s["zones"][name][0],
                            zone_end=s["zones"][name][1],
                            active_bytes=n,
                            full_page_bytes=size,
                            streams=len(active),
                            effective=all(equal),
                            fields=s["fields"][name] == t["fields"][name],
                            pages=s["sent_pages"][name] == t["sent_pages"][name],
                            source_page_sha=s["sent_pages"][name][-1],
                            target_page_sha=t["sent_pages"][name][-1],
                        )
                    )
                a, b = s["blocks"], t["targets"]
                pairs = [
                    (j, k)
                    for src, dst in zip(a, b)
                    for j, k in zip(src[-len(dst) :], dst, strict=True)
                ]
                assert (
                    len(set(v for k, v in pairs))
                    == len(pairs)
                    == len(set(k for k, v in pairs))
                )
                joins = sum(
                    r + 1 == u and k + 1 == v
                    for (r, k), (u, v) in zip(pairs, pairs[1:])
                )
                stats = y.get("nixl_stats", [])
                wire = [
                    (r["bytes_transferred"][i], r["num_descriptors"][i], val * 1e3)
                    for r in stats
                    for i, val in enumerate(r["transfer_duration"])
                ]
                nregions = device["D"]["registration_regions"]
                assert nbytes == sum(
                    group[1] * len(ids)
                    for group, ids in zip(device["D"]["groups"], b, strict=True)
                )
                assert item["moved_blocks"] == sum(aa != bb for aa, bb in pairs)
                field_count = 96 - len(item["mismatch"])
                active_count = 96 - len(item["effective_mismatch"])
                page_count = 96 - len(item["page_mismatch"])
                guard_bytes = t["canary_pages"] * device["D"]["groups"][0][1]
                verdict.update(
                    owners=96,
                    fields=field_count,
                    active=active_count,
                    full_pages=page_count,
                    regions=item["canary_regions"],
                    canaries=item["canaries"],
                    checked_guard_bytes=guard_bytes,
                    exhaustive=item["exhaustive"],
                    trigger=item["first_d"][0],
                    d_position=item["first_d"][2][0][1],
                    block_pairs=len(pairs),
                    moved=item["moved_blocks"],
                    consecutive=joins,
                    sent_page_bytes=nbytes,
                    active_bytes=logical,
                    conv_page_bytes=conv_total,
                    conv_active_bytes=conv_live,
                    raw_descriptors=nregions * len(pairs),
                    adjacent_prediction=nregions * (len(pairs) - joins),
                    reads=len(wire),
                    observed_descriptors=sum(z[1] for z in wire),
                    wire_bytes=sum(z[0] for z in wire),
                    nixl_ms=sum(z[2] for z in wire),
                    state_ok=(
                        field_count == active_count == page_count == 96
                        and item["canaries"]
                        and verdict["matched_p_frontier"]
                        and item["first_d"][2][0][1:3] == [nr, 1]
                        and item["moved_blocks"]
                        and len(wire) == 1
                        and nbytes == wire[0][0]
                    ),
                )
            rows.append(verdict)
    for key, seq in [
        ("precision", logs),
        ("sessions", statuses),
        ("state-check", rows),
        ("owner-digests", owners),
        ("row-guards", gates),
        ("routes", graph),
        ("direct-reads", paths),
    ]:
        if seq:
            table(dest / (key + ".csv"), seq)
    dump(dest / "logits-steps.json", cjson)
    result = {}
    for a in sorted(set(s["arm"] for s in statuses)):
        batch = [r for r in rows if r["arm"] == a]
        entries = [r for r in batch if not r["native"]]
        gx = [r for r in gates if r["arm"] == a]
        result[a] = dict(
            checks=len(batch),
            tokens=sum(r["output_match"] for r in batch),
            all_logits=sum(bool(r["logits"]) for r in batch),
            valid_legs=sum(1 for r in entries if r["state_ok"]),
            owners=sum(r["active"] for r in entries),
            logical=sum(r["active_bytes"] for r in entries),
            guard_failures=sum(
                r["visits"] for r in gx if not (r["fields"] and r["checks"])
            ),
            padded_visits=sum(r["visits"] for r in gx if r["dummy"] > 0),
            slot_checked=sum(
                r["visits"] for r in gx if r["dummy"] > 0 and r["slot_guard"]
            ),
            raw_desc=sum(r["raw_descriptors"] for r in entries),
            obs_desc=sum(r["observed_descriptors"] for r in entries),
            desc_matches=sum(
                r["adjacent_prediction"] == r["observed_descriptors"] for r in entries
            ),
        )
    dump(dest / "audits.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    records(a.runs, a.dest)
