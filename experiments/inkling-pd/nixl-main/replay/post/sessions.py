"""Persist failed attempts, immutable identifiers and startup proofs, without copying credentials."""

from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import csv
import re
import shutil
from reduce import read, lines, table, dump


def hash_file(f):
    h = hashlib.sha256()
    with f.open("rb") as rd:
        for x in iter(lambda: rd.read(2**20), b""):
            h.update(x)
    return h.hexdigest()


def run(root, ident, dest, final=False):
    dest.mkdir(parents=True, exist_ok=True)
    early = dest / "attempts"
    early.mkdir(exist_ok=True)
    entries = []
    service = []
    versions = []
    direct = []
    checks = []
    env = None
    split = (root / (ident + "-diag2") / "unpacked").exists()
    for folder in sorted(root.glob(ident + "*")):
        if not folder.is_dir() or not (folder / "unpacked").exists():
            continue
        label = folder.name[len(ident) :].lstrip("-") or "initial"
        d = folder / "unpacked"
        for marker in sorted((folder / "parts").glob("*.verified")):
            comp = marker.with_suffix(".tgz")
            h = comp.with_suffix(".tgz.sha256").read_text().split()[0]
            if final:
                assert hash_file(comp) == h
            component = d / "archives" / (marker.stem + ".SHA256SUMS")
            assert component.is_file()
            members = component.read_text().splitlines()
            for s in members:
                expected, path = s.split("  ", 1)
                assert ".." not in Path(path).parts and not path.startswith("/")
                f = d / path
                assert f.is_file()
                if final:
                    assert hash_file(f) == expected
                checks.append(
                    dict(
                        session=label,
                        part=marker.stem,
                        file=path,
                        size=f.stat().st_size,
                        sha256=expected,
                    )
                )
            routed = split and (
                label in ("diag2", "life", "life2")
                or (label == "diag" and marker.stem in ("auditA", "close"))
            )
            entries.append(
                dict(
                    session=label,
                    component=marker.stem,
                    archive_bytes=comp.stat().st_size,
                    sha256=h,
                    members=len(members),
                    path=str(comp.relative_to(root)),
                    archive_location="nemo-server"
                    if routed
                    else "nemo-server + Network Volume",
                    volume=""
                    if routed
                    else "/workspace/results/pd261-w-"
                    + folder.name
                    + "/parts/"
                    + comp.name,
                )
            )
        if (d / "exit.rc").exists():
            e = read(d / "runs/environment.json")
            if env is None:
                env = {k: e[k] for k in ("gpus", "packages", "version", "vllm_pin")}
            assert all(env[k] == e[k] for k in env)
            row = dict(
                session=label,
                exit_code=int((d / "exit.rc").read_text()),
                start=int((d / "start.unix").read_text()),
                end=int((d / "end.unix").read_text()),
                no_gpu_processes=(d / "processes.txt").read_text().strip() == "",
                matrix=e["plan_sha256"],
                stopped_mib=[],
            )
            with (d / "gpu-end.csv").open() as fp:
                for x in list(csv.reader(fp))[1:]:
                    if len(x) >= 3:
                        row["stopped_mib"].append(x[2].strip())
            service.append(row)
            if label == "initial":
                shutil.copy2(d / "runs/topology.txt", dest / "topology.txt")
        for p in sorted((d / "runs").glob("*/version.json")):
            name = p.parent.name
            t = read(p)
            rec = dict(
                session=label,
                arm=name,
                commit=t.get("commit"),
                overrides=t.get("profiler_control_metadata_only"),
                stage_complete=(p.parent / "complete.json").exists(),
                failure=(p.parent / "failure.txt").exists(),
            )
            if (p.parent / "formal.jsonl").exists():
                measured = list(lines(p.parent / "counts.jsonl"))
                if measured:
                    rec.update(measured[-1])
            versions.append(rec)
            for role in "PD":
                if not (p.parent / (role + ".log")).exists():
                    continue
                tx = (
                    (p.parent / (role + ".log"))
                    .read_text(errors="replace")
                    .splitlines()
                )
                form = []
                for i, v in enumerate(tx):
                    if "remote memory read" in v.lower() and "cuda" in v.lower():
                        group = tx[i : i + 18]
                        if any("cuda_ipc/cuda" in ell for ell in group):
                            form.append(i + 1)
                stamp = next((q for q in tx if "Initializing a V1 LLM engine" in q), "")
                dtype_match = re.search(r"dtype=([^,]+)", stamp)
                q_match = re.search(r"quantization=([^,]+)", stamp)
                direct.append(
                    dict(
                        session=label,
                        arm=name,
                        role=role,
                        native_cuda_read_log_lines=len(form),
                        line_nos=" ".join(map(str, form[:12])),
                        engine_dtype=dtype_match.group(1) if dtype_match else None,
                        quantization=q_match.group(1) if q_match else None,
                    )
                )
    table(dest / "archives.csv", entries)
    table(dest / "archive-files.csv", checks)
    table(dest / "sessions.csv", service)
    table(dest / "launches.csv", versions)
    table(dest / "ucx.csv", direct)
    if env:
        dump(dest / "software.json", env)
    d0 = root / ident / "unpacked/runs/auditG"
    if d0.exists():
        err = (d0 / "P.log").read_text(errors="replace").splitlines()
        idx = next(
            j for j, t in enumerate(err) if "line 1413, in annotate_profile" in t
        )
        sample = [
            f"{j + 1:4d} {err[j][:360]}"
            for j in range(max(0, idx - 2), min(len(err), idx + 3))
        ]
        assert "iteration_details" in "\n".join(sample)
        (early / "initial-profiler.txt").write_text("\n".join(sample) + "\n")
    ctrl = root / (ident + "-main") / "unpacked/runs/G"
    good = root / (ident + "-w2") / "unpacked/runs/G"
    if ctrl.exists() and good.exists():
        invalid = []
        nreq = 0
        errs = []
        g = {}
        for w in lines(good / "formal.jsonl"):
            for r in w["requests"]:
                g[w["key"], r["j"]] = r
        for w in lines(ctrl / "formal.jsonl"):
            nreq += len(w["requests"])
            invalid.append(
                dict(
                    key=w["key"],
                    phase=w["phase"],
                    attempts=len(w["requests"]),
                    fails=w["failed"],
                    tps=w["tps"],
                    wall_s=w["elapsed"],
                )
            )
            for r in w["requests"]:
                if r["status"] == "PASS":
                    continue
                q = g[w["key"], r["j"]]
                errs.append(
                    dict(
                        key=w["key"],
                        index=r["j"],
                        delivered=len(r["ids"]),
                        first_token=r["ids"][0] if r["ids"] else None,
                        symptom=str(r.get("error", ""))[:128],
                        corrected_length=len(q["ids"]),
                        corrected_prefix_match=q["ids"][: len(r["ids"])] == r["ids"],
                        corrected_status=q["status"],
                    )
                )
        table(early / "prior-client-windows.csv", invalid)
        table(early / "prior-client-failures.csv", errs)
        print(
            len(invalid),
            "superseded windows",
            nreq,
            "attempts with",
            len(errs),
            "failures",
        )
    ug = root / (ident + "-diag") / "unpacked/runs/auditG/unicode-verification.json"
    if ug.exists():
        out = []
        for item in read(ug):
            out.append(
                dict(
                    index=item["index"],
                    new_token_count=item["total"],
                    old_error=item["old_error"],
                    format_chars=item["format_chars"],
                    first_ids=item["first"],
                    http_chunks=len(item["chunks"]),
                )
            )
        table(early / "wire-replay.csv", out)
    print(
        len(service),
        "stopped sessions,",
        len(entries),
        "parts,",
        sum(r["archive_bytes"] for r in entries),
        "bytes, full reread:",
        final,
    )
    if final:
        assert all(s["no_gpu_processes"] for s in service)
        if split:
            assert {
                s["session"]: s["exit_code"]
                for s in service
                if s["session"] in ("diag", "diag2", "life", "life2")
            } == {"diag": 1, "diag2": 0, "life": 1, "life2": 0}
            initial_life = root / (ident + "-life") / "unpacked/runs/lifecycle"
            assert "successor" in (initial_life / "failure.txt").read_text()
            assert any(
                x.get("case") == "abort-0-after" and x["action"] == "accepted"
                for x in lines(initial_life / "D-events.jsonl")
            )
            assert (
                root / (ident + "-life2") / "unpacked/runs/lifecycle/complete.json"
            ).is_file()
            kits = [root / (tag + "-kit") / "SHA256SUMS" for tag in ("life", "life2")]
            one, two = (set(k.read_text().splitlines()) for k in kits)
            assert len(one ^ two) == 2 and all(
                x.endswith("scripts/pd_life.py") for x in one ^ two
            )
            assert (
                root / (ident + "-diag") / "unpacked/runs/auditA/complete.json"
            ).is_file()
            assert (root / "diag-kit/SHA256SUMS").read_bytes() == (
                root / "diag2-kit/SHA256SUMS"
            ).read_bytes()
        assert {s["session"] for s in service} >= {
            "initial",
            "main",
            "one",
            "w2",
            "final",
            "diag",
            "life",
        }
    return entries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("ident")
    p.add_argument("dest", type=Path)
    p.add_argument("--full-verify", action="store_true")
    a = p.parse_args()
    run(a.root, a.ident, a.dest, a.full_verify)
