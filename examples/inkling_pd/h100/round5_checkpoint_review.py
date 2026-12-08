"""Review two extracted I83pbQ evidence directories without requiring GPUs or tensors."""

import argparse
import json
from collections import Counter
from pathlib import Path


def read(file):
    return json.loads(file.read_bytes())


def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def review(services, checkpoint):
    pd = services / "pd-smoke"
    (native,) = (services / "chunk").glob("round5-native-*")
    worker = records(native / "worker.jsonl")
    cap = [s for s in worker if s["wave"] == "chunkcap"]
    coverage = read(native / "native-input-check.json")
    replays = {}
    for i in (1, 2, 3):
        wave = f"chunkrep{i}"
        rep = [s for s in worker if s["wave"] == wave]
        slots, planner = set(), []
        slot_steps = 0
        for j, (a, b) in enumerate(zip(cap, rep, strict=True)):
            if a["order"] != b["order"]:
                raise ValueError("actual request order changed")
            slots.update(zip(a["slots"], b["slots"], strict=True))
            slot_steps += a["slots"] != b["slots"]
            if a["attention"] != b["attention"]:
                indices = []
                for k, (m, n) in enumerate(
                    zip(a["attention"]["plans"], b["attention"]["plans"], strict=True)
                ):
                    if m == n:
                        continue
                    x = dict(m["fields"])
                    y = dict(n["fields"])
                    left = x.pop("scheduler_metadata")
                    right = y.pop("scheduler_metadata")
                    assert x == y and m["type"] == n["type"] and left["shape"] == right["shape"]
                    indices.append(
                        dict(
                            plan=k,
                            changed=[
                                idx
                                for idx, (u, v) in enumerate(
                                    zip(left["values"], right["values"], strict=True)
                                )
                                if u != v
                            ],
                            expected=left["values"],
                            actual=right["values"],
                        )
                    )
                planner.append(
                    dict(
                        step=j,
                        rows=a["order"],
                        positions=a["positions"],
                        seq_lens=a["seq_lens"],
                        indices=indices,
                    )
                )

        def tokens(w):
            return [r["tokens"] for r in read(native / f"{w}.json")]

        replays[wave] = dict(
            steps=len(rep),
            slot_step_differences=slot_steps,
            slot_mapping=sorted(slots),
            planner=planner,
            coverage=coverage["coverage"][wave],
            http_tokens_match=tokens("chunkcap") == tokens(wave),
        )
    responses = read(pd / "responses.json")
    ev = [r for f in pd.glob("events-*.jsonl") for r in records(f)]

    def one(**filters):
        (e,) = [r for r in ev if all(r.get(k) == v for k, v in filters.items())]
        return e

    handoffs = []
    targets = {}
    samples = records(pd / "round5-decode/samples.jsonl")
    geo = records(pd / "round5-decode/geometry.jsonl")
    for response in responses:
        row, ticket = response["row"], response["ticket"]
        source, dest = [
            one(event="request", role=r, ticket=ticket)["rid"] for r in ("prefill", "decode")
        ]
        handle = one(event="handle", role="decode", rid=dest, producer=source)
        tid = handle["transfer"]
        stats = one(event="telemetry", transfer=tid)
        done = one(event="state", transfer=tid, state="DONE")
        assert (
            one(event="submit", transfer=tid)["ns"]
            <= done["ns"]
            <= one(event="finished_recving", rid=dest, role="decode")["ns"]
            <= one(event="admit", rid=dest, role="decode")["ns"]
        )
        for role, rid in (("prefill", source), ("decode", dest)):
            assert (
                one(event="acquire", rid=rid, role=role)["blocks"]
                == one(event="retire", rid=rid, role=role)["blocks"]
            )
        pairs = list(zip(handle["remote"], handle["local"], strict=True))
        runs = len(pairs) - sum(
            v == u + 1 and y == x + 1 for (u, x), (v, y) in zip(pairs, pairs[1:])
        )
        handoffs.append(
            dict(
                row=row,
                submitted=len(pairs),
                consecutive_id_runs=runs,
                telemetry=stats["count"],
                bytes=stats["bytes"],
                output_tokens=len(response["tokens"]),
            )
        )
        if row not in (1, 4):
            continue
        src, dst = [read(pd / f"round5-{r}/request-{row}/map.json") for r in ("prefill", "decode")]
        plan = read(pd / f"round5-decode/read-plan-{row}.json")
        receipt = read(pd / f"receipt-{row}.json")["transfer"]
        assert receipt["remote_request_id"] == plan["producer"] == source and plan["rid"] == dest
        assert (
            plan["remote"] == receipt["remote_block_ids"]
            and plan["generation"] == receipt["remote_registration_generation"]
        )
        expected = []
        size = 0
        assert src["layout"].keys() == dst["layout"].keys() and len(src["layout"]) == 96
        for name, m in src["layout"].items():
            n = dst["layout"][name]
            group = m["transfer_group"]
            assert group == n["transfer_group"] and m["page_bytes"] == n["page_bytes"]
            local = plan["local"][group]
            remote = plan["remote"][group][-len(local) :]
            mapped = [
                [info["region_start"] + b for b in blocks]
                for info, blocks in ((m, remote), (n, local))
            ]
            assert all(
                ids[-len(info["descriptors"]) :] == info["descriptors"]
                for info, ids in zip((m, n), mapped, strict=True)
            )
            expected.extend(zip(*mapped, strict=True))
            size += len(local) * m["page_bytes"]
        assert Counter(expected) == Counter(pairs) and size == stats["bytes"]
        index = 16 if row == 1 else 5
        (sam,) = [s for s in samples if s["request"] == row and s["position"] == 127 + index]
        (ref,) = [
            s
            for s in cap
            if any(x["request"] == row and x["position"] == 127 + index for x in s["samples"])
        ]
        (dec,) = [
            s
            for s in geo
            if s["op"] == "CODA"
            and any(
                r["request"] == row and r["start"] <= sam["position"] < r["end"] for r in s["rows"]
            )
        ]
        native_target = coverage["targets"]["chunkcap"][str(row)]
        targets[row] = dict(
            output_index=index,
            position=sam["position"],
            prefix_matches=native_target["prefix"] == response["tokens"][:index],
            native_chosen=native_target["chosen"],
            pd_chosen=sam["observed"],
            pd_forced=sam["forced"],
            native_order=ref["order"],
            pd_order=dec["order"],
            native_padded=ref["padded"],
            pd_padded=dec["padded"],
            pd_greedy_differences=[
                s["position"] - 127
                for s in samples
                if s["request"] == row and s["observed"] != s["forced"]
            ],
        )
    return dict(
        handoffs=handoffs,
        targets=targets,
        replays=replays,
        state_word_counts_from_previous_device_readback=read(checkpoint / "c8-offline-check.json"),
        raw_state_files_available=any(pd.rglob("*.safetensors")),
        raw_table_files_available=any(native.glob("*.npz")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("service_logs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    a = cli.parse_args()
    print(json.dumps(review(a.service_logs, a.checkpoint), indent=2))
