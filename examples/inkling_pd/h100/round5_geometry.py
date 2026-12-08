"""Check a normalized capture and an independent replay against one frozen plan."""

import argparse
import json
from copy import deepcopy
from pathlib import Path


class Mismatch(ValueError):
    def __init__(self, path, reason):
        self.path = path
        super().__init__(reason)


def require(ok, path, reason):
    if not ok:
        raise Mismatch(path, reason)


def fields(obj, path, **types):
    require(isinstance(obj, dict), path, "expected object")
    for key, kind in types.items():
        require(key in obj, f"{path}.{key}", "missing")
        require(type(obj[key]) is kind, f"{path}.{key}", f"expected {kind.__name__}")


def integers(values, path, allow_empty=False):
    require(type(values) is list and (allow_empty or values), path, "expected array")
    require(all(type(v) is int and v >= 0 for v in values), path, "invalid index")


def tensor(value, path):
    fields(value, path, shape=list, stride=list, dtype=str)
    integers(value["shape"], path + ".shape")
    integers(value["stride"], path + ".stride")
    require(
        len(value["shape"]) == len(value["stride"]) and value["dtype"],
        path,
        "incomplete tensor layout",
    )


def normalized(doc, kind):
    fields(doc, "$", schema=str, kind=str, run=str, geometry=dict)
    require(
        doc["schema"] == "round5.geometry.v1" and doc["kind"] == kind,
        "$.kind",
        "wrong schema or provenance",
    )
    require(bool(doc["run"].strip()), "$.run", "missing run identity")
    g = deepcopy(doc["geometry"])
    fields(g, "geometry", cohort=list, groups=list, block_sizes=dict, stages=list, steps=list)
    prompts = {}
    for i, row in enumerate(g["cohort"]):
        p = f"cohort[{i}]"
        fields(row, p, request=str, prompt=list, history=list)
        rid = row["request"]
        require(rid and rid not in prompts, p + ".request", "invalid or duplicate ID")
        integers(row["prompt"], p + ".prompt")
        integers(row["history"], p + ".history", allow_empty=True)
        prompts[rid] = row["prompt"] + row["history"]
    groups = g["groups"]
    require(
        groups and all(type(k) is str and k for k in groups) and len(set(groups)) == len(groups),
        "groups",
        "invalid cache groups",
    )
    require(
        set(g["block_sizes"]) == set(groups)
        and all(type(v) is int and v > 0 for v in g["block_sizes"].values()),
        "block_sizes",
        "missing or invalid page geometry",
    )
    stages = g["stages"]
    require(len(stages) == 5, "stages", "expected five ordered stages")
    for stage, name in zip(stages, ("PRELUDE", "CORE0", "CORE1", "CORE2", "CODA")):
        fields(stage, "stages", name=str, layers=list)
        require(stage["name"] == name, "stages.name", "invalid pass order")
        integers(stage["layers"], "stages.layers")
    require(prompts and g["steps"], "steps", "empty capture")
    slot_owners, generations, physical_ids, page_owners = {}, {}, {}, {}
    next_position, alias_pages = {}, {}
    for i, step in enumerate(g["steps"]):
        p = f"steps[{i}]"
        fields(
            step,
            p,
            index=int,
            events=list,
            active=list,
            spans=list,
            padded=int,
            tokens=list,
            positions=list,
            logits_indices=list,
            layouts=dict,
            visits=list,
            attention=dict,
        )
        require(step["index"] == i, p + ".index", "step gap")
        for j, event in enumerate(step["events"]):
            ep = f"{p}.events[{j}]"
            fields(event, ep, action=str, request=str, slot=int, generation=int)
            r, s, epoch = event["request"], event["slot"], event["generation"]
            require(r in prompts and s >= 0 and epoch >= 0, ep, "invalid slot event")
            if event["action"] == "admit":
                require(
                    s not in slot_owners
                    and r not in (v[0] for v in slot_owners.values())
                    and epoch > generations.get(s, -1),
                    ep,
                    "slot still live or stale",
                )
                slot_owners[s] = (r, epoch)
                generations[s] = epoch
            else:
                require(
                    event["action"] == "retire" and slot_owners.get(s) == (r, epoch),
                    ep,
                    "unmatched retirement",
                )
                del slot_owners[s]
        active = step["active"]
        require(
            all(type(r) is str for r in active)
            and len(set(active)) == len(active)
            and set(active) == {v[0] for v in slot_owners.values()},
            p + ".active",
            "active requests disagree with scheduler events",
        )
        require(step["visits"] == stages, p + ".visits", "missing or reordered layer visit")
        padded = step["padded"]
        integers(step["logits_indices"], p + ".logits_indices", allow_empty=True)
        for key in ("tokens", "positions"):
            integers(step[key], p + "." + key)
            require(len(step[key]) == padded, p + "." + key, "padded extent mismatch")
        fields(step["layouts"], p + ".layouts", tokens=dict, positions=dict, hidden=dict)
        for key, layout in step["layouts"].items():
            tensor(layout, p + ".layouts." + key)
            require(layout["shape"][0] == padded, p + ".layouts." + key, "wrong row count")
        a = step["attention"]
        fields(
            a,
            p + ".attention",
            query_offsets=list,
            seq_lens=list,
            dispatch=str,
            mask=str,
            splits=list,
        )
        integers(a["splits"], p + ".attention.splits", allow_empty=True)
        require(a["dispatch"] and a["mask"], p + ".attention", "missing dispatch or mask")
        offsets, seq_lens, seen, logits_rows = [0], [], set(), set()
        require(step["spans"], p + ".spans", "no scheduled input")
        for j, span in enumerate(step["spans"]):
            sp = f"{p}.spans[{j}]"
            fields(
                span,
                sp,
                request=str,
                role=str,
                slot=int,
                generation=int,
                start=int,
                end=int,
                rows=list,
                sample=list,
                pages=dict,
                write_slots=dict,
                short_conv=dict,
            )
            r, start, end = span["request"], span["start"], span["end"]
            require(
                r in active
                and r not in seen
                and slot_owners.get(span["slot"]) == (r, span["generation"]),
                sp + ".slot",
                "owner or generation mismatch",
            )
            seen.add(r)
            require(span["role"] in ("prefill", "decode"), sp + ".role", "unknown role")
            require(
                0 <= start < end <= len(prompts[r]) and next_position.get(r, start) == start,
                sp + ".start",
                "invalid or discontinuous chunk",
            )
            next_position[r] = end
            stop = offsets[-1] + end - start
            rows = list(range(offsets[-1], stop))
            require(stop <= padded and span["rows"] == rows, sp + ".rows", "invalid query rows")
            require(
                step["tokens"][rows[0] : stop] == prompts[r][start:end],
                sp + ".rows",
                "tokens do not match frozen prefix",
            )
            require(
                step["positions"][rows[0] : stop] == list(range(start, end)),
                sp + ".start",
                "positions disagree with chunk",
            )
            offsets.append(stop)
            seq_lens.append(end)
            if span["sample"]:
                integers(span["sample"], sp + ".sample")
                require(
                    len(span["sample"]) == 2
                    and span["sample"][0] == rows[-1]
                    and span["sample"][1] < len(step["logits_indices"])
                    and step["logits_indices"][span["sample"][1]] == rows[-1]
                    and span["sample"][1] not in logits_rows,
                    sp + ".sample",
                    "invalid final token row or duplicate logits row",
                )
                logits_rows.add(span["sample"][1])
            conv = span["short_conv"]
            fields(
                conv,
                sp + ".short_conv",
                layout=dict,
                history_positions=list,
                channels=list,
                storage_offset=int,
            )
            tensor(conv["layout"], sp + ".short_conv.layout")
            integers(conv["history_positions"], sp + ".short_conv.history_positions", True)
            integers(conv["channels"], sp + ".short_conv.channels")
            require(
                conv["storage_offset"] >= 0, sp + ".short_conv.storage_offset", "negative offset"
            )
            require(
                set(span["pages"]) == set(groups) and set(span["write_slots"]) == set(groups),
                sp + ".pages",
                "cache group missing",
            )
            for group, refs in sorted(span["pages"].items()):
                gp = sp + ".pages." + group
                require(type(refs) is list and refs, gp, "empty block table")
                blocks = {}
                for k, ref in enumerate(refs):
                    rp = f"{gp}[{k}]"
                    fields(
                        ref,
                        rp,
                        pool=str,
                        physical=int,
                        block=int,
                        owner=str,
                        generation=int,
                        offset=int,
                        alias=str,
                    )
                    require(
                        ref["owner"] == r
                        and ref["pool"]
                        and ref["alias"]
                        and min(ref[n] for n in ("physical", "block", "generation", "offset")) >= 0,
                        rp,
                        "invalid private page",
                    )
                    pool = physical_ids.setdefault(ref["pool"], {})
                    raw = ref["physical"]
                    identity = (r, ref["alias"])
                    page = (ref["pool"], raw)
                    previous = page_owners.get(page)
                    epoch = ref["generation"]
                    if previous and (epoch, identity) != previous:
                        require(
                            epoch > previous[0] and previous[1][0] not in active,
                            rp,
                            "stale generation or overlapping private page owners",
                        )
                    page_owners[page] = (epoch, identity)
                    alias_key = (ref["pool"], r, epoch, ref["alias"])
                    require(
                        alias_pages.setdefault(alias_key, raw) == raw,
                        rp + ".alias",
                        "same backing alias points at different pages",
                    )
                    require(ref["block"] not in blocks, rp + ".block", "duplicate logical block")
                    blocks[ref["block"]] = ref
                    ref["physical"] = pool.setdefault(raw, len(pool))
                writes = span["write_slots"][group]
                wp = sp + ".write_slots." + group
                require(
                    type(writes) is list and len(writes) == end - start,
                    wp,
                    "missing per-token write slots",
                )
                for index, write in enumerate(writes):
                    fields(write, wp, physical=int, offset=int)
                    block, offset = divmod(start + index, g["block_sizes"][group])
                    ref = blocks.get(block)
                    require(
                        ref is not None
                        and physical_ids[ref["pool"]].get(write["physical"]) == ref["physical"]
                        and write["offset"] == ref["offset"] + offset,
                        f"{wp}[{index}]",
                        "worker write slot differs from block table",
                    )
                    write["physical"] = ref["physical"]
        require(
            logits_rows == set(range(len(step["logits_indices"]))), p + ".spans", "logits row gap"
        )
        require(
            a["query_offsets"] == offsets and a["seq_lens"] == seq_lens,
            p + ".attention",
            "attention lengths disagree with physical rows",
        )
    return g


def compare(left, right, path):
    require(type(left) is type(right), path, "different types")
    if isinstance(left, dict):
        for key in sorted(left.keys() | right.keys()):
            require(key in left and key in right, f"{path}.{key}", "field set differs")
            compare(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list):
        require(len(left) == len(right), path, "array length differs")
        for i, (x, y) in enumerate(zip(left, right)):
            compare(x, y, f"{path}[{i}]")
    else:
        require(left == right, path, f"{left!r} != {right!r}")


def verify(plan, capture, replay):
    arm = "plan"
    try:
        expected = normalized(plan, "plan")
        for arm, trace in (("capture", capture), ("replay", replay)):
            observed = normalized(trace, "observed")
            require(
                arm != "replay" or trace["run"] != capture["run"],
                "$.run",
                "capture and replay share a run ID",
            )
            compare(expected, observed, "geometry")
    except Mismatch as exc:
        return dict(status="UNMATCHED_GEOMETRY", arm=arm, field=exc.path, reason=str(exc))
    result = dict(status="MATCHED_GEOMETRY", steps=len(expected["steps"]))
    if "outputs" in capture and "outputs" in replay:
        result["recorded_outputs_equal"] = capture["outputs"] == replay["outputs"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "capture", "replay"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = verify(
        *(
            json.loads(file.read_text(encoding="utf-8"))
            for file in (args.plan, args.capture, args.replay)
        )
    )
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(int(report["status"] != "MATCHED_GEOMETRY"))
