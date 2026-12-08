"""Collect the native half of Round 5, or check a native capture offline."""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from native_batch_controls import HERE, run, save


def make_plan(case):
    rows = {
        "chunk": list(range(8)),
        "n0c1": [0],
        "n0c4": list(range(4)),
        "n1c4": list(range(4)),
        "n2c4": [0, 1, 2, 4],
        "c8": list(range(8)),
    }[case]
    lengths = {str(i): (1 if case.startswith("n0") else 32) for i in rows}
    if case == "chunk":
        lengths.update({"0": 1, "2": 2, "3": 3, "7": 1})
    return {
        f"{case}{suffix}": dict(
            rows=rows,
            lengths=lengths,
            probe=(suffix != "off"),
            replay_from=case + "cap" if suffix.startswith("rep") else None,
        )
        for suffix in ("off", "cap", "rep1", "rep2", "rep3")
    }


def send_wave(url, wave, plan, prompts):
    barrier = threading.Barrier(len(plan["rows"]), timeout=30)

    def send(row):
        count = plan["lengths"][str(row)]
        rid = f"nb-{wave}-r{row}end"
        barrier.wait()
        response = requests.post(
            url + "/v1/completions",
            json=dict(
                model="inkling",
                request_id=rid,
                prompt=prompts[row],
                max_tokens=count,
                ignore_eos=True,
                temperature=0,
                seed=0,
                add_special_tokens=False,
                stream=False,
                return_token_ids=True,
            ),
            timeout=(10, 240),
        )
        response.raise_for_status()
        data = response.json()
        (choice,) = data["choices"]
        if choice["prompt_token_ids"] != prompts[row] or len(choice["token_ids"]) != count:
            raise ValueError(f"HTTP token mismatch for {rid}")
        return dict(row=row, id=data["id"], tokens=choice["token_ids"])

    with ThreadPoolExecutor(len(plan["rows"])) as pool:
        return list(pool.map(send, plan["rows"]))


def inspect_wave(out, wave, plan, prompts, batches, schedule, model):
    http = json.loads((out / f"{wave}.json").read_bytes())
    if [r["row"] for r in http] != plan["rows"]:
        raise ValueError("HTTP cohort mismatch")
    histories = {r["row"]: r["tokens"] for r in http}
    if any(len(tokens) != plan["lengths"][str(row)] for row, tokens in histories.items()):
        raise ValueError("HTTP generation length differs from plan")
    begin, end = model["core"]
    visits = (
        [(i, 0) for i in range(begin)]
        + [(i, p) for p in range(3) for i in range(begin, end)]
        + [(i, 0) for i in range(end, model["layers"])]
    )
    if model["passes"] != 3 or not model["cache_groups"] or not batches:
        raise ValueError("missing model or worker geometry")
    consumed = {row: 0 for row in histories}
    expected = {
        (r, p)
        for r, p in ((0, 127), (1, 143), (4, 132))
        if r in consumed and 0 <= p - len(prompts[r]) + 1 < len(histories[r])
    }
    found = set()
    signature = []
    for step, allocations in zip(batches, schedule, strict=True):
        order, offsets = step["order"], step["offsets"]
        if not all(f"nb-{wave}-r{r}end" in rid for rid, r in zip(step["ids"], order, strict=True)):
            raise ValueError("worker row IDs disagree with logical requests")
        for key in ("input_ids", "positions", "seq_lens", "logits_indices"):
            item = step["layouts"][key]
            if (
                len(item["shape"]) != 1
                or len(item["stride"]) != 1
                or not item["dtype"]
                or item["offset"] < 0
                or item["shape"][0]
                < (len(order) if key in ("seq_lens", "logits_indices") else step["padded"])
            ):
                raise ValueError("invalid input tensor layout")
        if (
            len(order) != len(set(order))
            or len(offsets) != len(order) + 1
            or offsets[0] != 0
            or offsets[-1] != step["actual"]
            or step["actual"] > step["padded"]
            or len(step["tokens"]) != step["padded"]
            or len(step["positions"]) != step["padded"]
            or len(step["slots"]) != len(order)
            or len(set(step["slots"])) != len(order)
            or [(v["layer"], v["pass_index"]) for v in step["visits"]] != visits
        ):
            raise ValueError("incomplete worker batch or layer sequence")
        by_request = dict(allocations)
        if set(by_request) != set(order) or len(allocations) != len(order):
            raise ValueError("worker and scheduler cohorts differ")
        if len(step["gather"]) != len(order) or len(step["seq_lens"]) != len(order):
            raise ValueError("incomplete sampler rows")
        for i, row in enumerate(order):
            lo, hi = offsets[i : i + 2]
            start = consumed[row]
            stop = start + hi - lo
            source = prompts[row] + histories[row][:-1]
            if (
                hi <= lo
                or hi - lo != by_request[row]
                or step["positions"][lo:hi] != list(range(start, stop))
                or step["tokens"][lo:hi] != source[start:stop]
                or step["seq_lens"][i] != stop
                or step["gather"][i] != hi - 1
            ):
                raise ValueError("worker prefix, gathered row or schedule differs")
            consumed[row] = stop
        with np.load(out / step["tables"], allow_pickle=False) as tables:
            groups = len(model["cache_groups"])
            if (
                set(tables.files) != {"writes"} | {f"group{i}" for i in range(groups)}
                or tables["writes"].shape != (groups, step["padded"])
                or any(
                    tables[f"group{i}"].ndim != 2 or tables[f"group{i}"].shape[0] < len(order)
                    for i in range(groups)
                )
            ):
                raise ValueError("incomplete worker block tables")
        for s in step["samples"]:
            row, pos = s["request"], s["position"]
            i, j = s["request_row"], s["logits_row"]
            tok = pos - len(prompts[row]) + 1
            vec = np.load(out / s["file"], allow_pickle=False)
            if (
                (row, pos) not in expected
                or (row, pos) in found
                or order[i] != row
                or j != i
                or step["gather"][j] != s["token_row"]
                or step["positions"][s["token_row"]] != pos
                or vec.ndim != 1
                or vec.dtype != np.float32
                or np.isnan(vec).any()
                or np.isposinf(vec).any()
                or not np.isfinite(vec).any()
                or int(vec.argmax()) != s["chosen"]
                or histories[row][tok] != s["chosen"]
            ):
                raise ValueError("target HTTP token, sampler or full logits disagree")
            found.add((row, pos))
        signature.append(
            dict(
                order=order,
                slots=step["slots"],
                offsets=offsets,
                actual=step["actual"],
                padded=step["padded"],
                gather=step["gather"],
                tokens=step["tokens"][: step["actual"]],
                positions=step["positions"][: step["actual"]],
                visits=step["visits"],
                layouts=step["layouts"],
                allocations=allocations,
            )
        )
    if found != expected or any(
        consumed[r] != len(prompts[r]) + len(histories[r]) - 1 for r in consumed
    ):
        raise ValueError("incomplete wave")
    return signature


def analyze(out):
    def read(file):
        return json.loads((out / file).read_bytes())

    def records(file):
        return [json.loads(line) for line in (out / file).read_text().splitlines()]

    plans, model, prompts = (
        read("waves.json"),
        read("geometry-model.json"),
        read("round5-prompts.json"),
    )
    workers, schedules = records("worker.jsonl"), records("schedule.jsonl")
    admissions = records("admission.jsonl")
    capture = None
    comparisons = {}
    coverage = {}
    targets = {}
    for wave, plan in plans.items():
        events = [e for e in admissions if e["wave"] == wave]
        if [e["row"] for e in events if e["event"] == "enqueue"] != plan["rows"] or sorted(
            e["row"] for e in events if e["event"] == "arrive"
        ) != sorted(plan["rows"]):
            raise ValueError("incomplete cohort admission")
        histories = {r["row"]: r["tokens"] for r in read(f"{wave}.json")}
        targets[wave] = {
            str(r): dict(prefix=histories[r][:idx], chosen=histories[r][idx])
            for r, idx in ((0, 0), (1, 16), (4, 5))
            if r in histories and len(histories[r]) > idx
        }
        if not plan["probe"]:
            continue
        batches = [s for s in workers if s["wave"] == wave]
        wave_schedule = [s for s in schedules if s["wave"] == wave]
        if plan.get("replay_from"):
            expected = read(f"{plan['replay_from']}-allocations.json")
            if [s["planned"] for s in wave_schedule] != expected:
                raise ValueError("scheduler did not consume the frozen replay plan")
            if [s["allocations"] for s in wave_schedule] != expected:
                return dict(status="UNMATCHED_GEOMETRY", wave=wave, field="scheduler.allocations")
        sig = inspect_wave(
            out, wave, plan, prompts, batches, [s["allocations"] for s in wave_schedule], model
        )
        slot_rows = {}
        for s in batches:
            for slot, row in zip(s["slots"], s["order"], strict=True):
                slot_rows.setdefault(slot, set()).add(row)
        coverage[wave] = dict(
            chunk_split=any(
                any(0 < s["seq_lens"][i] < len(prompts[r]) for i, r in enumerate(s["order"]))
                for s in batches
            ),
            nonzero_target_row=any(x["request_row"] > 0 for s in batches for x in s["samples"]),
            slot_reuse=any(len(rows) > 1 for rows in slot_rows.values()),
        )
        if capture is None:
            capture = sig
        else:
            comparisons[wave] = sig == capture
    covered = all(all(c.values()) for w, c in coverage.items() if w.startswith("chunk"))
    return dict(
        replays_match_recorded_inputs=comparisons,
        coverage=coverage,
        targets=targets,
        status="NATIVE_INPUTS_REPEAT"
        if len(comparisons) == 3 and all(comparisons.values()) and covered
        else "UNMATCHED_GEOMETRY",
        pending=[
            "cache relocation and effective Short Conv state",
            "matched colocated and PD replay",
            "NIXL lifecycle",
        ],
    )


class NativeExperiment:
    def __init__(self, case):
        self.case = case
        self.plan = make_plan(case)

    def configure(self, cmd, env, out, fixed):
        self.prompts = json.loads((HERE / "results/round5-design/history.json").read_bytes())[
            "prompts"
        ]
        if self.prompts != fixed:
            raise ValueError("historical prompts differ from runner")
        if self.case == "chunk":
            self.prompts[7] = (fixed[7] * 5)[:513]
        save(out / "round5-prompts.json", self.prompts)
        save(out / "waves.json", self.plan)
        cmd[cmd.index("--worker-extension-cls") + 1] = "round5_native_probe.Round5NativeObserver"
        cmd.extend(["--scheduler-cls", "round5_schedule.NativeReplayScheduler"])

    def execute(self, url, out, fixed):
        from check import rpc, wait_for_idle

        (model,) = rpc(url, method="round5_model_geometry")
        save(out / "geometry-model.json", model)
        for wave, plan in self.plan.items():
            if plan["probe"]:
                rpc(url, True, method="round5_observe")
            try:
                save(out / f"{wave}.json", send_wave(url, wave, plan, self.prompts))
                wait_for_idle([url])
                if wave.endswith("cap"):
                    entries = map(json.loads, (out / "schedule.jsonl").read_text().splitlines())
                    save(
                        out / f"{wave}-allocations.json",
                        [e["allocations"] for e in entries if e["wave"] == wave],
                    )
            finally:
                if plan["probe"]:
                    rpc(url, False, method="round5_observe")
        result = analyze(out)
        save(out / "native-input-check.json", result)
        if result["status"] != "NATIVE_INPUTS_REPEAT":
            raise ValueError("native replay did not repeat the recorded inputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    start = sub.add_parser("collect")
    start.add_argument(
        "--case", required=True, choices=["chunk", "n0c1", "n0c4", "n1c4", "n2c4", "c8"]
    )
    start.add_argument("--out", required=True, type=Path)
    start.add_argument("--gpu", type=int, default=0)
    start.add_argument("--port", type=int, default=20480)
    sub.add_parser("inspect").add_argument("folder", type=Path)
    args = cli.parse_args()
    if args.action == "inspect":
        result = analyze(args.folder)
        print(json.dumps(result, indent=2))
        raise SystemExit(int(result["status"] != "NATIVE_INPUTS_REPEAT"))
    run(args, NativeExperiment(args.case))
