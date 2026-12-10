import os, time, threading
from pathlib import Path
from state_wave import fixed

ns = {}
for f in ("client-b.py", "workloads.py"):
    exec(compile(Path(f).read_bytes(), f, "exec"), ns)
n = int(os.environ["QUAL_TP"])
reply = ns["post"]("/collective_rpc", json={"method": "arm_boundary", "args": []})
assert sorted(r["rank"] for r in reply["results"]) == list(range(n))
ns["rpc"] = lambda mode: None
if os.environ.get("EXACT_LARGE") == "1":
    source = Path(os.environ["FROZEN_DIR"])
    import json

    ss = json.loads((source / "stages-0.jsonl").read_text().splitlines()[0])["rows"]
    ids = [int(x[0].split("qualC8s")[-1].split("-")[0]) for x in ss]
    pos = [x[1] for x in ss]
    targets = len(ids)
    ids += sorted(set(range(8)) - set(ids))[: (8 if n == 2 else 4) - targets]

    def big(*_):
        def one(j):
            m = ids[j]
            ln = int(os.environ["QUAL_PROMPT"])
            pr = (
                ns["prompt"](m, ln) + [42] * (pos[j] - ln)
                if j < targets
                else ns["prompt"](m, 1)
            )
            return ns["post"](
                "/v1/completions",
                json=dict(
                    model="inkling",
                    prompt=pr,
                    max_tokens=8,
                    temperature=0,
                    ignore_eos=True,
                    allowed_token_ids=[42],
                    seed=2411 + m,
                    return_token_ids=True,
                    request_id=f"qualC8s{m}",
                ),
                timeout=150,
            )

        return ns["group"](one, len(ids))

    fixed = big
t = threading.Thread(
    target=fixed,
    args=(
        ns,
        "Recovery",
        8,
        [int(os.environ["QUAL_PROMPT"])] * 8,
        [int(os.environ["QUAL_OUTPUT"])] * 8,
    ),
    daemon=True,
)
t.start()
for _ in range(1700):
    if all((Path("data") / f"end-{r}").exists() for r in range(n)):
        os._exit(0 if not list(Path("data").glob("error-*")) else 2)
    if not t.is_alive():
        os._exit(3)
    time.sleep(0.1)
os._exit(4)
