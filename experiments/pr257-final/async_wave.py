"""Close a real stream while four survivors continue; retain independent request IDs."""

import concurrent.futures as cf
import json
import time
from pathlib import Path

import requests


def run(client):
    url = client["url"]

    def victim():
        body = dict(
            model="inkling",
            prompt=client["prompt"](4, 64),
            max_tokens=96,
            temperature=0,
            seed=2415,
            ignore_eos=True,
            request_id="cancelwave-s4",
            stream=True,
            return_token_ids=True,
        )
        ids = []
        with requests.post(url + "/v1/completions", json=body, stream=True, timeout=(5, 90)) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b"data: {"):
                    ids.extend(json.loads(line[6:])["choices"][0].get("token_ids") or [])
                    if ids:
                        marker = Path(client["root"]) / "cancel-forward-0.json"
                        deadline = time.monotonic() + 12
                        while not marker.exists() and time.monotonic() < deadline:
                            time.sleep(0.005)
                        if not marker.exists():
                            raise ValueError("no matching five-row worker submission")
                        return ids
        raise ValueError("stream completed before target cancellation")

    client["control"]("ownership", True)
    client["observe"]("cancelwave")
    client["control"]("arm_cancel")
    try:
        with cf.ThreadPoolExecutor(6) as pool:
            client["pause"]()
            try:
                survivors = [
                    pool.submit(
                        client["complete"], "cancelwave", i, client["prompt"](i, 64), 96, 2411 + i
                    )
                    for i in range(4)
                ]
                aborted = pool.submit(victim)
                time.sleep(0.4)
            finally:
                client["resume"]()
            partial = aborted.result(100)
            extra = client["complete"]("replacement", 0, client["prompt"](5, 64), 48, 2416)
            client["write"](
                "cancel_outputs",
                dict(
                    partial=partial, replacement=extra, survivors=[f.result(100) for f in survivors]
                ),
            )
        # The first replacement may legally get a different slot. Occupy all eight
        # positions in a new wave and inspect the real allocator's assignments.
        later = client["group"](
            lambda i: client["complete"]("afterreuse", i, client["prompt"](i, 64), 8, 3100 + i),
            8,
        )
        client["write"]("reuse_outputs", later)
        from state_wave import fixed

        client["write"]("reuse_fixed", fixed(client, "AfterReuse", 8, [64] * 8, [5] * 8))
    finally:
        client["control"]("disarm_cancel")
        client["observe"]("off")
        client["control"]("ownership", False)
