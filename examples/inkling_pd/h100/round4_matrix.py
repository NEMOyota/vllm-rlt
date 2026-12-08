"""Diagnostic-only C1/C8 controls on the same checkpoint, inputs, and two services."""

import argparse
import json
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from directed import history_replay
from qualification import preflight, required, services
from round4_evidence import analyze, logical_id, logit_metrics


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def matched_observations(folder, focus):
    def load(name):
        return [json.loads(s) for s in (folder / (name + ".jsonl")).read_text().splitlines()]

    geometry = {}
    for sample in load("geometry"):
        row = sample["row"]
        sample["order"] = [logical_id(rid) for rid in sample["order"]]
        fields = {
            "tokens",
            "padded",
            "dtype",
            "logits_indices",
            "token_ids",
            "positions",
            "seq_counts",
        }
        if (
            not fields <= sample.keys()
            or sample["tokens"] > sample["padded"]
            or not (
                len(sample["token_ids"])
                == len(sample["positions"])
                == sample["tokens"]
                == sum(sample["seq_counts"])
                and len(sample["logits_indices"]) == 8
            )
        ):
            raise ValueError("incomplete physical sampler geometry")
        if (
            row in geometry
            or sample["position"] != 127
            or sample["order"] != list(range(8))
            or sample["order"][sample["index"]] != row
        ):
            raise ValueError("one ordered eight-row physical sampling batch was not observed")
        geometry[row] = sample
    if set(geometry) != set(range(8)):
        raise ValueError("incomplete matched sampling wave")
    groups = load("groups")
    core = set()
    for group in groups:
        for span in group["spans"]:
            span["request"] = logical_id(span["request"])
            if group["op"] == "CORE" and span["request"] == focus:
                core.add(span["depth"])
    if {g["op"] for g in groups} != {"PRELUDE", "CORE", "CODA"} or len(core) != 3:
        raise ValueError("incomplete group trace for the focus row")
    return geometry, groups


def compare_matched(folder, focus):
    arms = [folder / "round4-capture" / f"{label}-prefill" for label in ("reference", "pd")]
    try:
        a, b = (matched_observations(path, focus) for path in arms)
        if a != b:
            raise ValueError("physical sampling geometry or ordered scheduler spans differ")
        metrics = [
            logit_metrics(
                *(np.load(path / f"logits-{i}-127.npy", allow_pickle=False) for path in arms)
            )
            for i in range(8)
        ]
    except (FileNotFoundError, ValueError) as exc:
        return dict(status="BLOCKED", reason=str(exc))
    return dict(
        status="PASS" if all(x["fp32_bitwise_equal"] for x in metrics) else "FAIL",
        position=127,
        metrics=metrics,
    )


def matched_prefill(folder, args, history, focus):
    from bench import generate
    from check import rpc, wait_for_idle
    from qualification_cases import Unobserved, entries
    from round4_registration import read_evidence

    folder.mkdir()
    report = {}
    try:
        with services("D", folder, args, "matched") as (p, d, root):
            histories = [r["reference"] for r in history]
            tickets = [uuid.uuid4().hex for _ in history]
            prompts = [[(j * 17 + i * 113) % 10000 + 100 for j in range(128)] for i in range(8)]
            for ticket in tickets:
                (root / ticket).mkdir(mode=0o700)
            write(
                folder / "inputs.json",
                dict(
                    prompts=prompts,
                    tickets=tickets,
                    max_tokens=1,
                    temperature=0,
                    histories=histories,
                ),
            )
            for label in ("reference", "pd"):
                rpc(p, label, histories, focus, method="fixed_history")
                try:

                    def one(i):
                        tokens = []
                        params = {"rlt_pd_ticket": tickets[i]} if label == "pd" else None
                        tag = f"round4pair-{label}-qualhist{i}end"
                        generate(p, prompts[i], 1, params, [], tokens, request_id=tag)
                        if tokens != histories[i][:1]:
                            raise AssertionError("fixed first token mismatch")
                        return tokens

                    with ThreadPoolExecutor(8) as pool:
                        first = list(pool.map(one, range(8)))
                finally:
                    rpc(p, "off", [], method="fixed_history")

            def decode(i):
                tokens = []
                generate(d, prompts[i] + first[i], 1, {"rlt_pd_ticket": tickets[i]}, [], tokens)
                if len(tokens) != 1:
                    raise AssertionError("missing decode token")
                return tokens[0]

            with ThreadPoolExecutor(8) as pool:
                report["decode_tokens"] = list(pool.map(decode, range(8)))
            wait_for_idle([p, d])
            rows = entries(folder)
            report["reads"] = [read_evidence(rows, t) for t in tickets]
        report.update(compare_matched(folder, focus))
    except Unobserved as exc:
        report.update(status="BLOCKED", reason=str(exc))
    except Exception as exc:
        report.update(status="FAIL", reason=str(exc))
        raise
    finally:
        write(folder / "decision.json", report)
    return report["status"]


def run(args):
    from filelock import FileLock

    out = args.out.resolve(strict=True)
    if out.name != "h100-pd-round4":
        raise ValueError("use a distinct h100-pd-round4 qualification directory")
    with FileLock(str(out / "runner.lock"), timeout=0):
        required(out, "startup")
        required(out, "gate3")
        frozen = json.loads((out / "frozen.json").read_text())
        if frozen["mode"] != "hardware" or preflight() != frozen["runtime"]:
            raise ValueError("runtime differs from qualified startup")
        history = json.loads(args.source.read_bytes())
        if [x["request"] for x in history] != list(range(8)):
            raise ValueError("expected the original ordered C8 wave")
        case = Path(tempfile.mkdtemp(prefix="c8-diagnostic-", dir=out))
        print(case, flush=True)
        os.environ["RLT_ROUND4_CAPTURE"] = "1"
        server_args = SimpleNamespace(
            port=args.port, diag_bytes=frozen["diag_bytes"], fixed_bytes=frozen["fixed_bytes"]
        )
        with services("D", case, server_args, "history") as (p, d, root):
            from bench import run_one
            from check import wait_for_idle

            for width, indices in ((1, [args.focus_row]), (8, list(range(8)))):
                wave = case / f"c{width}"
                wave.mkdir()
                selected = [dict(history[j], request=i) for i, j in enumerate(indices)]
                source = wave / "input-history.json"
                write(source, selected)
                # The observer writes to the service evidence directory. Preserve each
                # width separately before another call can append to the same logs.
                for mode in ("single", "pd"):

                    def submit(j):
                        prompt = [(offset * 17 + j * 113) % 10000 + 100 for offset in range(128)]
                        return run_one(p, d, root, mode, prompt, 32, j, backend="nixl", tp=1)

                    with ThreadPoolExecutor(width) as pool:
                        write(wave / f"natural-{mode}.json", list(pool.map(submit, indices)))
                    wait_for_idle([p, d])
                history_replay(
                    p, d, root, case, source, prompt_rows=indices, focus_row=args.focus_row
                )
                for f in [
                    *case.glob("fixed-*.jsonl"),
                    case / "natural-source.json",
                    case / "first-divergence.json",
                    case / "round4-capture",
                ]:
                    f.rename(wave / f.name)
                write(wave / "sampler-comparison.json", analyze(wave))
                report = json.loads((wave / "first-divergence.json").read_text())
                first = report["first"]
                if first:
                    paths = [
                        wave
                        / "round4-capture"
                        / f"{label}-{first[key]['role']}"
                        / f"logits-{first[key]['row']}-{first[key]['position']}.npy"
                        for label, key in (("reference", "reference"), ("pd", "pd"))
                    ]
                    write(
                        wave / "first-logit-metrics.json",
                        logit_metrics(*(np.load(f) for f in paths)),
                    )
                ref = json.loads((wave / "natural-single.json").read_text())
                pd = json.loads((wave / "natural-pd.json").read_text())
                write(
                    wave / "natural-comparison.json",
                    [
                        dict(prompt_row=j, equal=a["tokens"] == b["tokens"])
                        for j, a, b in zip(indices, ref, pd, strict=True)
                    ],
                )
        compare_projection(case)
        compare_widths(case, args.focus_row)
        compare_activations(case)
        matched = matched_prefill(case / "matched-prefill", server_args, history, args.focus_row)
        natural = {
            w: json.loads((case / w / "natural-comparison.json").read_text()) for w in ("c1", "c8")
        }
        # A matched layer-0 control alone cannot qualify full-model batch invariance.
        write(
            case / "decision.json",
            dict(
                focus=args.focus_row,
                natural="PASS"
                if all(r["equal"] for rows in natural.values() for r in rows)
                else "FAIL",
                matched_prefill=matched,
                full_trajectory_kernel_attribution="BLOCKED",
                performance_eligible=False,
            ),
        )
        return case


def compare_projection(case):
    for wave in (case / "c1", case / "c8"):
        folder = wave / "round4-capture"
        controls = {}
        for name in ("q", "r", "gate", "sink", "k", "v"):
            a = folder / "reference-prefill"
            b = folder / "pd-prefill"
            for label, left, right in (
                ("matched", a / f"common-full-{name}.npy", b / f"common-full-{name}.npy"),
                ("batch", a / f"common-full-{name}.npy", a / f"common-singleton-{name}.npy"),
            ):
                if not left.exists() or not right.exists():
                    controls[f"{name}-{label}"] = {
                        "status": "BLOCKED",
                        "reason": "missing projected row",
                    }
                    continue
                x, y = (np.load(p).reshape(-1) for p in (left, right))
                controls[f"{name}-{label}"] = (
                    logit_metrics(x, y)
                    if min(x.size, y.size) > 1
                    else {"fp32_bitwise_equal": bool(np.array_equal(x.view("u4"), y.view("u4")))}
                )
        write(wave / "projection-controls.json", controls)


def compare_activations(case):
    for wave in (case / "c1", case / "c8"):
        dirs = [wave / "round4-capture" / f"{name}-prefill" for name in ("reference", "pd")]
        sequences = [
            [json.loads(line) for line in (d / "sequence.jsonl").read_text().splitlines()]
            if (d / "sequence.jsonl").exists()
            else []
            for d in dirs
        ]
        a, b = ([r["name"] for r in s] for s in sequences)
        if not a or a != b or len(set(a)) != len(a):
            write(
                wave / "first-observed-activation.json",
                {
                    "status": "BLOCKED",
                    "reason": "missing or different operator sequence",
                    "reference": a,
                    "pd": b,
                },
            )
            continue
        first = None
        for i, name in enumerate(a):
            x, y = (np.load(d / f"{name}.npy") for d in dirs)
            if x.shape != y.shape or not np.array_equal(x.view("u4"), y.view("u4")):
                first = dict(name=name, reference=sequences[0][i], pd=sequences[1][i])
                if x.shape == y.shape and x.size >= 2:
                    metrics = logit_metrics(x.reshape(-1), y.reshape(-1))
                    first["metrics"] = {
                        k: v for k, v in metrics.items() if k not in ("reference", "pd")
                    }
                break
        write(wave / "first-observed-activation.json", dict(compared_sequence=a, first=first))


def compare_widths(case, focus_row):
    """Compare one original prompt and its 32 fixed tokens in all four arms."""
    arms = [(width, label) for width in (1, 8) for label in ("reference", "pd")]
    comparisons = {}
    for i, left in enumerate(arms):
        for right in arms[i + 1 :]:
            rows = []
            for pos in range(127, 159):
                vectors = []
                for width, label in (left, right):
                    role = "decode" if label == "pd" and pos > 127 else "prefill"
                    path = (
                        case
                        / f"c{width}"
                        / "round4-capture"
                        / f"{label}-{role}"
                        / f"logits-{0 if width == 1 else focus_row}-{pos}.npy"
                    )
                    vectors.append(np.load(path, allow_pickle=False))
                rows.append(dict(position=pos, **logit_metrics(*vectors)))
            comparisons[f"{left[1]}-C{left[0]}__{right[1]}-C{right[0]}"] = rows
    write(case / "cross-width-logits.json", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=20180)
    parser.add_argument("--focus-row", type=int, choices=range(8), default=7)
    run(parser.parse_args())
