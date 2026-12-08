"""Verify a quiescent producer cache re-registration using a disposable service pair."""

import argparse
import json
import tempfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import requests
from filelock import FileLock
from qualification import preflight, required, services
from qualification_cases import Unobserved, entries


def snapshot(p, d):
    from check import rpc

    deadline = time.monotonic() + 40
    while True:
        rows = [rpc(url, method="round4_registration")[0] for url in (p, d)]
        if all(
            not (r["pending_handshakes"] or r["ready_callbacks"] or any(r["resources"].values()))
            for r in rows
        ):
            return rows
        if time.monotonic() >= deadline:
            raise Unobserved(f"native quiescence unconfirmed: {rows}")
        time.sleep(0.2)


def read_evidence(rows, ticket):
    requests = [r for r in rows if r["event"] == "request" and r.get("ticket") == ticket]
    ids = {r["rid"] for r in requests if r["role"] == "decode"}
    events = [r for r in rows if r.get("rid") in ids and r["role"] == "decode"]
    producers = {r["rid"] for r in requests if r["role"] == "prefill"}
    done = {r["transfer"] for r in events if r.get("state") == "DONE"}
    submit = {r["transfer"] for r in events if r["event"] == "submit"}
    reads = {r["transfer"] for r in events if r["event"] == "telemetry" and r["bytes"] > 0}
    if (
        len(requests) != 2
        or {r["role"] for r in requests} != {"prefill", "decode"}
        or not reads
        or reads != done
        or reads != submit
        or {r.get("producer") for r in events if r["event"] == "submit"} != producers
    ):
        raise Unobserved("missing ticket-linked native READ evidence")
    return dict(ticket=ticket, requests=requests, transfers=sorted(reads))


def transfer(p, d, root, folder):
    from bench import generate
    from check import wait_for_idle

    prompt = list(range(100, 132))
    ticket = uuid.uuid4().hex
    directory = root / ticket
    directory.mkdir(mode=0o700)
    tokens, ref = [], []
    try:
        generate(p, prompt, 2, None, [], ref)
        generate(p, prompt, 1, {"rlt_pd_ticket": ticket}, [], tokens)
        (receipt,) = directory.glob("sample-*")
        desc = json.loads(receipt.read_bytes())["transfer"]
        generate(d, prompt + tokens, 1, {"rlt_pd_ticket": ticket}, [], tokens)
        wait_for_idle([p, d])
        evidence = read_evidence(entries(folder), ticket)
        if len(tokens) != 2 or tokens != ref:
            raise AssertionError("post-registration tokens differ from colocated control")
        return dict(
            **evidence,
            tokens=tokens,
            engine=desc["remote_engine_id"],
            generation=desc["remote_registration_generation"],
            snapshots=snapshot(p, d),
        )
    finally:
        import shutil

        shutil.rmtree(directory)


def verify(before, after):
    if before["engine"] != after["engine"]:
        raise Unobserved("producer engine changed identity")
    if (
        after["generation"] <= before["generation"]
        or before["snapshots"][0]["registration_sha"] == after["snapshots"][0]["registration_sha"]
    ):
        raise Unobserved("new producer registration not observed")
    dest = after["snapshots"][1]
    if dest["reported_epochs"].get(after["engine"]) != after["generation"]:
        raise AssertionError("consumer registration differs from live producer")
    if before["snapshots"][1]["peers"] != dest["peers"]:
        raise AssertionError("remote-agent count changed after quiescence")


def run(out, port):
    out = out.resolve(strict=True)
    if out.name != "h100-pd-round4":
        raise ValueError("expected isolated round-4 output directory")
    with FileLock(str(out / "runner.lock"), timeout=0):
        required(out, "startup")
        required(out, "gate3")
        frozen = json.loads((out / "frozen.json").read_bytes())
        if frozen["mode"] != "hardware" or frozen["runtime"] != preflight():
            raise ValueError("runtime differs from qualified startup")
        folder = Path(tempfile.mkdtemp(dir=out, prefix="registration-"))
        args = SimpleNamespace(
            port=port, diag_bytes=frozen["diag_bytes"], fixed_bytes=frozen["fixed_bytes"]
        )
        report = {}
        try:
            with services("D", folder, args, "registration") as (p, d, root):
                report["before"] = transfer(p, d, root, folder)
                for method, params in (
                    ("sleep", {"level": 1, "mode": "wait", "reset_connector": "true"}),
                    ("wake_up", {}),
                ):
                    response = requests.post(p + "/" + method, params=params, timeout=180)
                    report[method] = dict(http=response.status_code, body=response.text[:1000])
                    if not response.ok:
                        raise Unobserved(f"producer {method} unavailable: {response.status_code}")
                report["after"] = transfer(p, d, root, folder)
                verify(report["before"], report["after"])
            report["status"] = "PASS"
        except Exception as exc:
            report.update(
                status="BLOCKED" if isinstance(exc, Unobserved) else "FAIL", reason=str(exc)
            )
            raise
        finally:
            (folder / "registration.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=20380)
    args = parser.parse_args()
    run(args.out, args.port)
