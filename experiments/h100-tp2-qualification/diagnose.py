"""GPU client running in an isolated attempt cwd containing the frozen Phase B drivers."""

import json
import os
import sys
from pathlib import Path
from plan import WIDTHS
from validate import paths, rng_rows

# Legacy functions use the arm directory and read their endpoint from argv[1].
cli_arm = sys.argv[1]
exec(Path("client-b.py").read_text())
exec(Path("workloads.py").read_text())
job = json.loads(os.environ["QUAL_JOB"])
arm_code = job["arm"]


def capture_wave(label, n, method=None, physical=None):
    """Decoys have the same prefill; shrink only after the first token."""
    width = physical or n
    native = arm_code == "D"
    name = ("witness" if native else "qualC") + str(n)

    def one(j):
        k = 5 if j < n or label == "Physical" else 1
        b = dict(
            model="inkling",
            prompt=prompt(j, 32),
            max_tokens=k,
            ignore_eos=True,
            temperature=0,
            allowed_token_ids=[42],
            return_token_ids=True,
            request_id=name + "s" + str(j),
        )
        ids = post("/v1/completions", json=b, timeout=150)["choices"][0]["token_ids"]
        if ids != [42] * k:
            raise ValueError((j, k, ids))
        return ids

    return group(one, width)


def witness(label):
    native = arm_code == "D"
    if native:
        control("native_capture", label)
        control("native_states", True)
    else:
        rpc("on-pad" + label)
    try:
        for n, w in [(3, 4), (5, 8), (7, 8)]:
            write(
                "forced",
                dict(label=label, live=n, ids=capture_wave(label, n, physical=w)),
            )
    finally:
        if native:
            control("native_states", False)
            control("native_capture", "off")
            for p in list(root.glob("native-states-r*.npz")) + list(
                root.glob("native-path-r*.json")
            ):
                p.rename(
                    p.with_name(p.name.replace("native-", "native-" + label + "-"))
                )
        else:
            rpc("off")


def traces():
    observe("coverage")
    try:
        for n in WIDTHS:
            ids = group(lambda j: complete("width" + str(n), j, prompt(j, 3), 8), n)
            write("width-outputs", [n, ids])
    finally:
        observe("off")
    paths(root, "coverage", WIDTHS)
    transitions()
    rows = paths(root, "transitions", [], target=False)
    seq = [v["path"] for v in rows if not v["prefill"] and v["op"] == "prelude"]
    compressed = [x for i, x in enumerate(seq) if i == 0 or seq[i - 1] != x]
    if not any(
        compressed[i : i + 3] == ["graph", "eager", "graph"]
        for i in range(len(compressed) - 2)
    ):
        raise ValueError("UNCOVERED graph/eager/graph")
    exec(Path("scope.py").read_text(), globals())
    for depth in (2, 3):
        observed = []
        for rank in (0, 1):
            trace = json.loads((root / f"scope{depth}-rank{rank}.json").read_text())
            steps = [
                v
                for _, _, kind, v, *_ in trace["rows"]
                if kind == "stage" and not any(span[4] for span in v[1])
            ]
            if not steps:
                raise ValueError("UNCOVERED short-depth scope")
            padded = any(v[2] and v[2] > len(v[1]) for v in steps)
            if padded != (depth == 3):
                raise ValueError("incorrect short-depth dispatch")
            observed.append(steps)
        if observed[0] != observed[1]:
            raise ValueError("short-depth rank divergence")
    control("decode_mask", "narrow")
    observe("mixeddepth")
    try:

        def one(j):
            loops = 2 if j < 2 else 3
            body = dict(
                model="inkling",
                prompt=prompt(j, 7),
                max_tokens=8,
                temperature=0,
                ignore_eos=True,
                request_id=f"depth{loops}s{j}",
                return_token_ids=True,
                vllm_xargs=dict(rlt_target_loops=loops),
            )
            ids = post("/v1/completions", json=body)["choices"][0]["token_ids"]
            if len(ids) != 8:
                raise ValueError("short response")
            return ids

        group(one, 5)
    finally:
        observe("off")
    evidence = paths(root, "mixeddepth", [])
    both = [
        v
        for v in evidence
        if not v["prefill"]
        and any("depth2s" in x for x in v["req"])
        and any("depth3s" in x for x in v["req"])
    ]
    if not both:
        raise ValueError("UNCOVERED live mixed-depth wave")
    # Prelude and shared Core iterations may legitimately replay a compatible plan.
    # Only reject required replay when the actual spans violate the pinned predicate.
    if any(v["required"] and not v["compatible"] for v in evidence):
        raise ValueError("mixed-depth ineligible padded replay")


def lifecycle():
    kind = job["kind"]
    if kind == "pressure":
        control("ownership", True)
        try:
            soak()
        finally:
            control("ownership", False)
        rng_witness()
        rng_rows(root)
        slots()
        end = json.loads((root / "pressure_end.jsonl").read_text().splitlines()[-1])
        if end["duration"] < 600 or any(
            end["metrics"][k] for k in ("kv", "waiting", "running")
        ):
            raise ValueError("pressure duration or drain")
        if any(root.glob("pressure*errors.jsonl")):
            raise ValueError("pressure request/metric failure")
    elif kind == "forced":
        for temp in (0, 0.85):

            def trial(tag):
                return group(
                    lambda j: complete(tag, j, prompt(j, 64), 96, 2411 + j, temp), 3
                )

            ref = trial("preemptref")
            res = trial("preempttest" + str(round(temp * 100)))
            write(
                "preempt_test",
                dict(mode=arm_code, temp=temp, reference=ref, resumed=res),
            )
        # Matched-history runs replay baseline IDs while observing original sampler decisions.
        exec(Path("force-detail.py").read_text(), globals())
        if not (root / "preempt.jsonl").exists():
            raise ValueError("UNCOVERED real scheduler preemption")
    else:
        # Abort a queued HTTP stream before resuming admission.
        import socket
        from urllib.parse import urlsplit

        endpoint = urlsplit(url)
        pause()
        try:
            body = json.dumps(
                dict(
                    model="inkling",
                    prompt=prompt(1, 32),
                    max_tokens=64,
                    stream=True,
                    request_id="waitcancel",
                )
            ).encode()
            with socket.create_connection((endpoint.hostname, endpoint.port), 5) as s:
                s.sendall(
                    b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
                for _ in range(50):
                    if metric()["waiting"] > 0:
                        break
                    time.sleep(0.1)
                else:
                    raise ValueError("UNCOVERED waiting cancellation")
        finally:
            resume()
        # Generate the reference needed by the historical cancellation test on this same service.
        ref = group(
            lambda j: complete("cancelbaseline", j, prompt(j, 64), 96, 2411 + j), 3
        )
        (root / "cancel-reference.json").write_text(json.dumps(ref))
        exec(Path("cancel-control.py").read_text(), globals())
        settled = metric()
        write("drain", settled)
        if settled["waiting"] or settled["running"]:
            raise ValueError("service did not drain")


gate = job["gate"]


def main():
    if gate == "correctness" or gate == "tp1":
        if arm_code == "C" and gate == "correctness":
            traces()
            rng_witness()
            rng_rows(root)
            stochastic()
            import itertools

            samples = [
                json.loads(line)
                for line in (root / "sample.jsonl").read_text().splitlines()
            ]
            samples = {(v["live"], v["seed"], v["rep"]): v["ids"] for v in samples}
            for n in (3, 5, 7):
                sequences = set()
                for seed in (1747, 83, 9201):
                    runs = [
                        samples[n, seed, rep][:n]
                        for rep in ("shrink", "repeat", "physical")
                    ]
                    if (
                        runs[0] != runs[1]
                        or runs[0] != runs[2]
                        or any(len(v) != 12 for v in runs[0])
                    ):
                        raise ValueError("seeded sampling mismatch")
                    sequences.add(tuple(itertools.chain.from_iterable(runs[0])))
                if len(sequences) != 3:
                    raise ValueError("UNCOVERED seed variation")
        for label in (
            ["Physical", "Padded"]
            if arm_code == "D"
            else ["Physical", "Exact"]
            if arm_code == "B"
            else ["Padded"]
            if arm_code == "C"
            else ["Physical", "Exact"]
        ):
            witness(label)
        # Free generation is independent of the forced-history probes.
        write("greedy", group(lambda j: complete("greedy", j, prompt(j, 32), 8), 3))
    elif gate == "lifecycle":
        lifecycle()
    elif gate == "graph-cost":
        exec(Path("cost-waves.py").read_text(), globals())
        cost_waves()
        for live, bucket in ((3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128)):
            for physical in (0, live, bucket):
                control("decode_mask", [physical] if physical else [])
                switch(physical == bucket)
                tag = f"cost-kineto-{live}-{physical}"
                control("profile_width", tag, live)
                try:
                    group(lambda j: complete(tag, j, prompt(j, 16), 18), live)
                finally:
                    seen = control("profile_width", "off")["results"]
                if len(seen) != 2 or any(len(x) != 5 for x in seen):
                    raise ValueError("UNCOVERED kernel trace " + tag)
    elif gate == "fail-stop":
        if os.environ.get("QUAL_RECOVERY"):
            observe("recovered")
            try:
                for n in (2, 3):
                    group(lambda j: complete("restart" + str(n), j, prompt(j, 3), 8), n)
            finally:
                observe("off")
            paths(root, "recovered", [2, 3])
        else:
            control("arm_fault")
            group(lambda j: complete("faultwave", j, prompt(j, 3), 8), 3)


try:
    main()
except Exception as exc:
    (root / "client-error.json").write_text(json.dumps(dict(reason=str(exc))))
    raise
