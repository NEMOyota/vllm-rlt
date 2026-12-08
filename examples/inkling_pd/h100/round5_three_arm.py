"""Compare target physical inputs, logits and post-prefill state across three real runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from round5_layers import first_boundary
from round5_native import analyze
from round5_replay import verify_seal
from round5_tensor import metrics
from safetensors import safe_open
from state_contract import compare_state


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def geometry(order, offsets, tokens, positions, gather, padded, slots):
    return dict(
        order=order,
        offsets=offsets,
        tokens=tokens[: offsets[-1]],
        positions=positions[: offsets[-1]],
        gather=gather,
        padded=padded,
        slots=slots,
    )


def page_pattern(group_rows):
    # Independent physical pools may choose different block IDs. Within each
    # step, preserve the null page, alias topology, group, row and block order.
    rename = {}
    return [
        [[rename.setdefault(b, len(rename) + 1) if b else 0 for b in blocks] for blocks in group]
        for group in group_rows
    ]


def native_steps(native, wave, row, end):
    output = []
    specs = read(native / "geometry-model.json")["cache_groups"]
    for s in lines(native / "worker.jsonl"):
        if s["wave"] != wave or row not in s["order"]:
            continue
        i = s["order"].index(row)
        if s["positions"][s["offsets"][i]] > end:
            continue
        g = geometry(
            s["order"],
            s["offsets"],
            s["tokens"],
            s["positions"],
            s["gather"],
            s["padded"],
            s["slots"],
        )
        g["attention"] = s["attention"]
        g["seq_lens"] = s["seq_lens"]
        g["layouts"] = s["layouts"]
        with np.load(native / s["tables"], allow_pickle=False) as saved:
            groups = [
                [
                    saved[f"group{idx}"][
                        j, : (length + spec["block_size"] - 1) // spec["block_size"]
                    ].tolist()
                    for j, length in enumerate(s["seq_lens"])
                ]
                for idx, spec in enumerate(specs)
            ]
        g["page_pattern"] = page_pattern(groups)
        for op in ("PRELUDE", "CORE0", "CORE1", "CORE2", "CODA"):
            output.append((op, g))
    return output


def rlt_steps(folder, row, end):
    output = []
    for phase in ("prefill", "decode"):
        file = folder / f"round5-{phase}" / "geometry.jsonl"
        if not file.exists():
            continue
        for s in lines(file):
            if row not in s["order"]:
                continue
            target = s["rows"][s["order"].index(row)]
            if target["start"] > end:
                continue
            g = geometry(
                s["order"],
                [0] + [r["token_rows"][1] for r in s["rows"]],
                s["tokens"],
                s["positions"],
                s["logits_indices"],
                s["padded"],
                [r["state_slot"] for r in s["rows"]],
            )
            g["attention"] = s["attention"]
            g["seq_lens"] = s["seq_lens"]
            g["layouts"] = s["layouts"]
            groups = [
                [r["groups"][idx]["blocks"] for r in s["rows"]]
                for idx in range(len(s["rows"][0]["groups"]))
            ]
            g["page_pattern"] = page_pattern(groups)
            op = s["op"] + (str(target["pass_index"]) if s["op"] == "CORE" else "")
            output.append((op, g))
    return output


def compare_steps(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a[0] != b[0]:
            return dict(step=i, field="operation", expected=a[0], actual=b[0])
        for k in a[1]:
            if a[1][k] != b[1][k]:
                return dict(step=i, op=a[0], field=k)
    if not left or len(left) != len(right):
        return dict(field="step_count", expected=len(left), actual=len(right))
    return None


def semantic_state(left, right):
    src, dst = [read(x / "map.json") for x in (left, right)]
    if src["row"]["request"] != dst["row"]["request"]:
        raise ValueError("cache snapshots belong to different target rows")
    out = {}
    with (
        safe_open(left / "state.safetensors", framework="pt") as a,
        safe_open(right / "state.safetensors", framework="pt") as b,
    ):
        keys = set(a.keys())
        if (
            len(keys) != 96
            or keys != set(b.keys())
            or keys != set(src["layout"])
            or keys != set(dst["layout"])
        ):
            raise ValueError("incomplete logical state")
        for k in sorted(keys):
            m, n = src["layout"][k], dst["layout"][k]
            if any(m[field] != n[field] for field in ("first", "end", "ranges", "block_size")):
                raise ValueError("different logical state extents for " + k)
            x, y = a.get_tensor(k), b.get_tensor(k)
            if x.dtype != torch.bfloat16 or x.shape[0] != m["end"] - m["first"]:
                raise ValueError("invalid saved BF16 state")
            out[k] = compare_state(x, y, y, m["ranges"])
    return dict(
        owners=len(out),
        effective=sum(x["ref_p_effective"] for x in out.values()),
        padding=sum(x["ref_p_padding"] for x in out.values()),
        by_owner=out,
    )


def compare(native, colocated, pd, wave):
    baseline = analyze(native)
    if baseline["status"] != "NATIVE_INPUTS_REPEAT":
        raise ValueError("native capture and its three replays did not agree")
    if (
        not read(colocated / "wave-config.json")["colocated"]
        or read(pd / "wave-config.json")["colocated"]
    ):
        raise ValueError("wrong RLT control arms")
    if [s["row"] for s in read(native / f"{wave}.json")] != list(range(8)):
        raise ValueError("expected original C8 cohort")
    native_prompts = read(native / "round5-prompts.json")
    for arm in (colocated, pd):
        verify_seal(arm)
        if read(arm / "prompts.json") != native_prompts:
            raise ValueError("prompt cohorts differ")
    launch = read(native / "launch.json")
    identity = read(native / "identity.json")
    left, right = [read(a / "identity.json") for a in (colocated, pd)]
    if left["tool_commit"] != right["tool_commit"] or left["tool_commit"] != launch["git"]:
        raise ValueError("different diagnostic revisions across arms")
    if left["runtime"] != right["runtime"] or any(
        left["runtime"][k] != identity[k] for k in ("torch", "cuda")
    ):
        raise ValueError("incompatible runtime identities")

    def gpu_key(value):
        return str(value).lower().removeprefix("gpu-")

    if gpu_key(identity["gpu_uuid"]) != gpu_key(left["runtime"]["gpu_uuids"][0]):
        raise ValueError("native and colocated producer controls used different GPUs")
    fixed = read(native / "waves.json")[wave].get("fixed", False)
    if any(read(a / "wave-config.json")["fixed_history"] != fixed for a in (colocated, pd)):
        raise ValueError("mixed free generation and forced histories")
    handoff = read(pd / "handoff.json")
    if [r["row"] for r in handoff] != [1, 4] or any(r["word_mismatches"] for r in handoff):
        raise ValueError("missing or failed native READ handoff")
    report = {}
    for row, pos in ((1, 143), (4, 132)):
        sample = baseline["targets"][wave][str(row)]
        left = np.load(native / sample["file"], allow_pickle=False)
        traces = [
            native_steps(native, wave, row, pos),
            rlt_steps(colocated, row, pos),
            rlt_steps(pd, row, pos),
        ]
        mismatches = [compare_steps(traces[i], traces[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
        arrays = [left] + [
            np.load(a / f"round5-{role}" / f"logits-{row}-{pos}.npy", allow_pickle=False)
            for a, role in ((colocated, "prefill"), (pd, "decode"))
        ]
        folders = [
            native / f"state-{wave}-request-{row}",
            colocated / "round5-prefill" / f"request-{row}",
            pd / "round5-prefill" / f"request-{row}",
        ]
        report[row] = dict(
            position=pos,
            geometry_status="UNMATCHED_GEOMETRY" if any(mismatches) else "RECORDED_INPUTS_AGREE",
            first_geometry_difference=dict(
                zip(("native_colocated", "colocated_pd", "native_pd"), mismatches)
            ),
            observed_logits={
                label: metrics(arrays[i], arrays[j], "float32", logits=True)
                for label, i, j in (("native_colocated", 0, 1), ("colocated_pd", 1, 2))
            },
            post_prefill_state={
                label: semantic_state(folders[i], folders[j])
                for label, i, j in (("native_colocated", 0, 1), ("colocated_p", 1, 2))
            },
        )
        for label, i, j in (("native_colocated", 0, 1), ("colocated_pd", 1, 2)):
            folders = [
                root / f"layers-{row}-{pos}"
                for root in (native / wave, colocated / "round5-prefill", pd / "round5-decode")
            ]
            if not (folders[i].exists() or folders[j].exists()):
                continue
            report[row].setdefault("target_layer_comparison", {})[label] = first_boundary(
                folders[i], folders[j]
            )
    return dict(
        requests=report,
        scope=(
            "State/logit observations. Operator metadata and allocator generations "
            "require independent replay proof."
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "colocated", "pd", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--wave", default="c8cap")
    a = p.parse_args()
    result = compare(a.native, a.colocated, a.pd, a.wave)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(
        int(any(r["geometry_status"] == "UNMATCHED_GEOMETRY" for r in result["requests"].values()))
    )
