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


if kind == "forced":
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
elif kind == "cancel-free":
    namespace["cancel_with_survivors"]()
elif kind == "cancel":
    reference = wave("cancelbaseline", 3, 64, 96)
    (data / "cancel-reference.json").write_text(json.dumps(reference))
    exec(compile(Path("cancel-control.py").read_bytes(), "cancel-control.py", "exec"), namespace)
elif kind == "async-cancel":
    from async_wave import run

    run(namespace)
elif kind == "prefix":
    for tag in ("cold", "warm", "reuse"):
        write("prefix", dict(tag=tag, ids=wave(tag, 5, 64, 48)))
        response = namespace["requests"].get(namespace["url"] + "/metrics", timeout=8)
        response.raise_for_status()
        (data / (tag + ".metrics")).write_text(response.text)
elif kind == "natural":
    write("individual", wave("single", 1, 64, 96))
    observe("natural")
    try:
        write("concurrent", wave("natural", 5, 64, 96))
    finally:
        observe("off")
else:
    for width in (3, 5, 6, 7):
        observe("width" + str(width))
        try:
            write("width_outputs", [width, wave("width" + str(width), width, 32, 6)])
        finally:
            observe("off")
write("drain", metric())
