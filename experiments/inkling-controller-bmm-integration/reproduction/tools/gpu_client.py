"""Drive a disposable service using the archived inputs and client functions."""

import json
import os
from pathlib import Path

namespace = {}
for filename in ("client-b.py", "workloads.py"):
    exec(compile(Path(filename).read_bytes(), filename, "exec"), namespace)
group, complete, prompt, control, write, observe, metric = (
    namespace[k] for k in ("group", "complete", "prompt", "control", "write", "observe", "metric")
)
kind = os.environ["QUAL_CASE"]
arm = os.environ["QUAL_ARM"]
namespace["arm_code"] = arm
data = namespace["root"]


def wave(tag, count, length, output, temp=0):
    return group(lambda j: complete(tag, j, prompt(j, length), output, 2411 + j, temp), count)


if os.environ["BI_SRC"].endswith("/standalone"):
    write("concurrent",wave("natural",8,8,88))
    from state_wave import fixed
    namespace["rpc"]=lambda *_:None
    write("fixed",fixed(namespace,"Recovery",8,[8]*8,[88]*8))
elif kind == "forced":
    for temperature in (0, 0.85):
        ref = wave("preemptref", 3, 64, 96, temperature)
        got = wave("preempttest" + str(round(temperature * 100)), 3, 64, 96, temperature)
        write("preempt_test", dict(mode=arm, temp=temperature, reference=ref, resumed=got))
    # The historical client reads the OFF baseline for all matched-history trials.
    if arm == "C" and not Path("shared-history.jsonl").exists():
        raise RuntimeError("missing independent OFF history")
    if arm == "C":
        # The legacy script reads ../shared-history.jsonl relative to its working directory.
        text = (
            Path("force-detail.py")
            .read_text()
            .replace("Path('../shared-history.jsonl')", "Path('shared-history.jsonl')")
        )
    else:
        text = Path("force-detail.py").read_text()
    exec(compile(text, "force-detail.py", "exec"), namespace)
elif kind == "tp1":
    if arm == "D":
        control("native_capture", "Physical")
        control("native_states", True)
        try:

            def one(j):
                body = dict(
                    model="inkling",
                    prompt=prompt(j, 32),
                    max_tokens=5,
                    temperature=0,
                    ignore_eos=True,
                    allowed_token_ids=[42],
                    return_token_ids=True,
                    request_id=f"witness3s{j}",
                )
                return namespace["post"]("/v1/completions", json=body)["choices"][0]["token_ids"]

            write("fixed", group(one, 4))
        finally:
            control("native_states", False)
            control("native_capture", "off")
    else:
        from state_wave import fixed

        write("fixed", fixed(namespace, "Physical", 3, [32] * 4, [5] * 4))
        write("logical", fixed(namespace, "Exact", 3, [32] * 4, [5, 5, 5, 1]))
    write("free", wave("greedy", 3, 32, 8))
elif kind == "cancel-free":
    namespace["cancel_with_survivors"]()
elif kind == "cancel":
    reference = wave("cancelbaseline", 3, 64, 96)
    (data / "cancel-reference.json").write_text(json.dumps(reference))
    exec(compile(Path("cancel-control.py").read_bytes(), "cancel-control.py", "exec"), namespace)
elif kind == "async-cancel":
    from async_wave import run

    run(namespace)
elif kind in ("prefix", "prefix-physical"):
    from state_wave import fixed

    control("ownership", True)
    count = 8 if kind == "prefix-physical" else 5
    budgets = [5] * count
    if count == 8 and arm == "C":
        budgets[5:] = [1] * 3
    for tag in ("cold", "warm", "reuse"):
        write("prefix", dict(tag=tag, ids=fixed(namespace, tag, 5, [128] * count, budgets)))
        response = namespace["requests"].get(namespace["url"] + "/metrics", timeout=8)
        response.raise_for_status()
        (data / (tag + ".metrics")).write_text(response.text)
    control("ownership", False)
    if kind == "prefix-physical":
        for tag in ("cold", "warm", "cold-repeat"):
            if tag != "warm":
                response = namespace["requests"].post(
                    namespace["url"] + "/reset_prefix_cache", timeout=15
                )
                response.raise_for_status()
            write("prefix-free", dict(tag=tag, ids=wave(tag, 5, 128, 16)))
elif kind == "depth":
    for depths in ([1] * 3, [2] * 3, [3] * 3, [1, 2, 3]):
        label = "depth" + "".join(map(str, depths))

        def request(j):
            result = namespace["post"](
                "/v1/completions",
                json=dict(
                    model="inkling",
                    prompt=prompt(j, 32),
                    max_tokens=5,
                    temperature=0,
                    ignore_eos=True,
                    return_token_ids=True,
                    request_id=f"{label}s{j}",
                    vllm_xargs=dict(rlt_target_loops=depths[j]),
                ),
            )
            return result["choices"][0]["token_ids"]

        observe(label)
        try:
            write("depth_outputs", [label, group(request, 3)])
        finally:
            observe("off")
elif kind == "natural":
    length = int(os.environ.get("QUAL_PROMPT", 64))
    output = int(os.environ.get("QUAL_OUTPUT", 96))
    live = int(os.environ.get("QUAL_LIVE", 7))
    write("natural-plan", dict(prompt=length, output=output, live=live))

    def counters(label):
        r = namespace["requests"].get(namespace["url"] + "/metrics", timeout=8)
        r.raise_for_status()
        (data / (label + ".metrics")).write_text(r.text)

    counters("before")
    write("individual", wave("single", 1, length, output))
    control("ownership", True)
    observe("natural")
    try:
        write("concurrent", wave("natural", live, length, output))
    finally:
        observe("off")
        control("ownership", False)
    counters("after")
    # Independent fixed-history wave samples only boundary positions using the historical worker.
    from state_wave import fixed

    write("fixed", fixed(namespace, "Recovery", live, [length] * live, [output] * live))
else:
    for width in (3, 5, 6, 7):
        observe("width" + str(width))
        try:
            write("width_outputs", [width, wave("width" + str(width), width, 32, 6)])
        finally:
            observe("off")
if arm == "C" and (
    kind == "async-cancel"
    or (
        kind == "natural"
        and os.environ["QUAL_TP"] == "4"
        and (data / "ranks.json").exists()
        and json.loads((data / "ranks.json").read_text())[0]["blocks"] == 3072
    )
):
    from state_wave import fixed

    write("tp-reference-fixed", fixed(namespace, "TPReference", 3, [32] * 4, [5] * 4))
    write("tp-reference-greedy", wave("tpcompare", 3, 32, 8))
write("drain", metric())
