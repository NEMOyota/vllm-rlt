"""Token, page and sampled-logit qualification on disposable local services."""

import json
import os
import shutil
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import requests
import torch
from bench import generate, run_one
from safetensors import safe_open
from state_contract import compare_state


def rpc(url, *args, method="observe"):
    response = requests.post(
        url + "/collective_rpc", json={"method": method, "args": args}, timeout=90
    )
    response.raise_for_status()
    return response.json()["results"]


def pairwise(root, length, tp, evidence=None):
    rows = []
    semantic = False
    if evidence is not None:
        from qualification_cases import verify_probe
        verify_probe(evidence)
        semantic = True
    for rank in range(tp):

        def page(label):
            return safe_open(root / label / f"pages.{rank}.safetensors", framework="pt")

        with page("ref") as ref, page("src") as src, page("dst") as dst:
            keys = set(ref.keys())
            if len(keys) != 96 or keys != set(src.keys()) or keys != set(dst.keys()):
                raise ValueError("expected all 96 attention and Short Conv cache layers")
            owners = [json.loads((root / role / f"owners-{rank}.json").read_text())
                      for role in ("ref", "src", "dst")]
            if any(keys != set(c) or c != owners[0] for c in owners):
                raise ValueError("owner contracts differ or do not cover all snapshots")
            for name in sorted(keys):
                tensors = [role.get_tensor(name) for role in (ref, src, dst)]
                meta = owners[0][name]
                conv = ".conv_state" in name
                if (tensors[0].ndim != 3 or list(tensors[0].shape[1:]) != meta["head_shape"]
                        or conv != (meta["ranges"] is not None)):
                    raise ValueError(f"missing owner or invalid head shape for {name}")
                counts = compare_state(*tensors, meta["ranges"])
                exact = (counts["ref_p_effective"] == 0 and counts["p_d_full"] == 0
                         and (semantic or counts["ref_p_padding"] == 0))
                rows.append(dict(kind="state", rank=rank, name=name, group=meta["group"],
                                 ranges=meta["ranges"], exact=exact, **counts))
        for pos in range(length - 1, length + 4):
            filename = f"logits-{rank}-{pos}.npy"
            ref = np.load(root / "ref" / filename)
            actual = np.load(root / ("src" if pos == length - 1 else "dst") / filename)
            rows.append(
                dict(
                    rank=rank,
                    pos=pos,
                    kind="logits",
                    exact=(ref.shape == actual.shape and ref.dtype == actual.dtype
                           and ref.tobytes() == actual.tobytes()),
                    max_abs=float(np.max(np.abs(ref - actual))),
                    argmax=bool(ref.argmax() == actual.argmax()),
                )
            )
    return rows


def wait_for_idle(urls):
    import re

    for _ in range(200):
        ok = True
        for url in urls:
            r = requests.get(url + "/metrics", timeout=10)
            r.raise_for_status()
            values = re.findall(
                r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)"
                r"\{[^}]*\} (\S+)",
                r.text,
                re.M,
            )
            ok &= len(values) == 3 and all(float(x) == 0 for _, x in values)
        if ok:
            return
        time.sleep(0.5)
    raise RuntimeError("request counts or KV usage did not return to zero")


def gated_read(p, d, root, case):
    # Keep one rank's genuine completion pending. The engine can still tick,
    # receive its timer and process client aborts on the ordinary API.
    prompt = list(range(100, 164))
    ticket = uuid.uuid4().hex
    directory = root / ticket
    directory.mkdir(mode=0o700)
    params = {"rlt_pd_ticket": ticket}
    first = []
    generate(p, prompt, 1, params, [], first)
    body = json.dumps(
        dict(model="inkling", prompt=prompt + first, max_tokens=4, temperature=0, vllm_xargs=params)
    ).encode()
    endpoint = urlparse(d)
    rpc(d, case, method="gate_ack")
    try:
        with socket.create_connection((endpoint.hostname, endpoint.port), timeout=60) as sock:
            headers = (
                f"POST /v1/completions HTTP/1.1\r\nHost: {endpoint.netloc}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            )
            sock.sendall(headers.encode() + body)
            deadline = time.monotonic() + 20
            while not (root / f"{case}.held").is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError("missing rank-zero native READ completion")
                time.sleep(0.02)
            if case == "timeout":
                with sock.makefile("rb") as stream:
                    response = stream.read()
                if b"timed out" not in response:
                    raise RuntimeError("waiting decoder did not report its timeout")
        if case == "cancel":
            # Give EngineCore a chance to observe the disconnected client.
            time.sleep(0.5)
    finally:
        (root / f"{case}.release").touch()
        try:
            wait_for_idle([p, d])
        finally:
            rpc(d, "off", method="gate_ack")
            shutil.rmtree(directory)
    if (root / f"{case}.early").exists():
        raise AssertionError("decode ran before every native READ acknowledgement arrived")
    print(json.dumps(dict(gated=case, completed_read=True, reclaimed=True)), flush=True)


def lifecycle(p, d, root, tp):
    prompt = list(range(101, 165))
    for fault in ["expired", "generation", "cancel"]:
        ticket = uuid.uuid4().hex
        folder = root / ticket
        folder.mkdir(mode=0o700)
        params = {"rlt_pd_ticket": ticket}
        try:
            first = []
            generate(p, prompt, 1, params, [], first)
            receipt = next(folder.glob("sample-*"))
            descriptor = json.loads(receipt.read_text())
            if fault == "expired":
                descriptor["transfer"]["remote_blocks_expiry_time"] = 0
            if fault == "generation":
                descriptor["transfer"]["remote_registration_generation"] += 1
            receipt.write_text(json.dumps(descriptor))
            body = dict(
                model="inkling",
                prompt=prompt + first,
                temperature=0,
                return_token_ids=True,
                max_tokens=400,
                ignore_eos=True,
                stream=True,
                vllm_xargs=params,
            )
            with requests.post(
                d + "/v1/completions", json=body, stream=True, timeout=(10, 120)
            ) as response:
                if fault == "cancel":
                    response.raise_for_status()
                    for line in response.iter_lines(chunk_size=1):
                        if line.startswith(b"data: {") and json.loads(line[6:]).get(
                            "choices", [{}]
                        )[0].get("token_ids"):
                            break
                    else:
                        raise RuntimeError("cancel case never decoded")
                elif response.ok and not any(b'"error"' in line for line in response.iter_lines()):
                    raise RuntimeError(f"{fault} descriptor accepted")
        finally:
            shutil.rmtree(folder)
        wait_for_idle([p, d])
        expected = run_one(p,d,root,"single",prompt,3,0)["tokens"]
        if run_one(p,d,root,"pd",prompt,3,0,backend="nixl",tp=tp)["tokens"] != expected:
            raise AssertionError(f"incorrect successor after {fault}")
        print(json.dumps(dict(fault=fault, reclaimed=True)), flush=True)


def correctness(p, d, root, tp, output, gate=None):
    lengths = {None: (32, 513), "short": (32,), "chunk": (513,), "life": ()}
    for length in lengths[gate]:
        folders = [root / s for s in ("ref", "src", "dst")]
        for f in folders:
            f.mkdir()
        prompt = [(i * 17) % 10000 + 100 for i in range(length)]
        rpc(p, "ref", length)
        try:
            ref = run_one(p, d, root, "single", prompt, 5, 0)["tokens"]
        finally:
            rpc(p, "off")
        rpc(p, "src", length, ref)
        rpc(d, "dst", length, ref)
        try:
            run_one(p, d, root, "pd", prompt, 5, 0, backend="nixl", tp=tp)
        finally:
            rpc(p, "off")
            rpc(d, "off")
        try:
            observations = pairwise(root, length, tp)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            observations = [dict(kind="comparison_error", exact=False, error=str(exc))]
        # Save observations before the independently generated request.
        (output / f"comparison-{length}.json").write_text(json.dumps(observations))
        logits = [r for r in observations if r["kind"] == "logits"]
        natural = run_one(p, d, root, "pd", prompt, 5, 0, backend="nixl", tp=tp)["tokens"]
        record = dict(length=length, tp=tp, colocated=ref, free=natural, logits=logits)
        (output / f"witness-{length}.json").write_text(json.dumps(record))
        for folder in folders:
            shutil.move(str(folder), output / f"{folder.name}-{length}")
        if ref != natural or len(logits) != 5 * tp or not all(r["exact"] for r in observations):
            raise RuntimeError(f"matched-history C1 witness diverged at length {length}")
    if gate in {"short", "chunk"}:
        return
    for width in (1, 4, 8):
        prompts = [[(j * 17 + i * 113) % 10000 + 100 for j in range(128)] for i in range(width)]

        def wave(mode):
            def submit(item):
                i, prompt = item
                return run_one(p, d, root, mode, prompt, 32, i, backend="nixl", tp=tp)["tokens"]

            with ThreadPoolExecutor(width) as pool:
                return list(pool.map(submit, enumerate(prompts)))

        expected = wave("single")
        actual = wave("pd")
        rows = [
            dict(request=i, reference=a, received=b, equal=a == b)
            for i, (a, b) in enumerate(zip(expected, actual, strict=True))
        ]
        (output / f"natural-c{width}.json").write_text(json.dumps(rows))
        wait_for_idle([p, d])
    lifecycle(p, d, root, tp)
    for case in ("cancel", "timeout"):
        gated_read(p, d, root, case)
        prompt=list(range(100,132))
        if run_one(p,d,root,"single",prompt,5,0)["tokens"] != run_one(p,d,root,"pd",prompt,5,0,backend="nixl",tp=tp)["tokens"]:
            raise AssertionError(f"incorrect successor after {case}")
    for path in output.glob("natural-c*.json"):
        if not all(row["equal"] for row in json.loads(path.read_text())):
            raise RuntimeError(f"concurrent free-generation divergence: {path}")
