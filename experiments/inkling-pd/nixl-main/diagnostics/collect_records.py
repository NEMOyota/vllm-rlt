"""Read the unpacked H100 archives. Emits no credentials or user text.
Run from the original experiment directory, without updating any archive.
"""

import csv
import hashlib
import json
import shlex
import sys
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(obj):
    return digest(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode())


root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows = list(csv.DictReader((root / "summary/records/archive-files.csv").open()))
entries = {(x["session"], x["part"], x["file"]): x for x in rows}
index = {
    (x["session"], x["arm"], int(x["source_line"])): x
    for x in csv.DictReader((root / "summary/window-index.csv").open())
}
arms = list(csv.DictReader((root / "summary/records/launches.csv").open()))
samples = [
    ("S", "F", "W3-c16-n32", 20),
    ("S", "F", "W2-c32-n64", 31),
    ("A", "G", "W3-c16-n32", 8),
]
stable = [
    x
    for x in csv.DictReader((root / "summary/stable-differences.csv").open())
    if (x["baseline"], x["arm"], x["case"], int(x["idx"])) in samples
]
assert len(stable) == len(samples)
launches = []
samples_out = []
source_count = 0
prompts = json.loads((root / "one-kit/plans/community-ids.json").read_bytes())
for row in stable:
    prompt = prompts[row["case"]][int(row["idx"])]
    req = dict(
        index=int(row["idx"]), arrival=0, prompt=prompt, count=128, allow_eos=False
    )
    assert row["prompt_sha256"] == sha(req)
    samples_out.append(
        {
            "identity": row,
            "prompt": prompt,
            "running": {row["baseline"]: [], row["arm"]: []},
        }
    )
for arm in arms:
    session = arm["session"]
    name = arm["arm"]
    prefix = "028sri0m6w8x66" + ("" if session == "initial" else "-" + session)
    rd = root / prefix / "unpacked" / "runs" / name

    def blob(key):
        b = (rd / key).read_bytes()
        raw = entries.get((session, name, "runs/" + name + "/" + key))
        assert raw and digest(b) == raw["sha256"], (session, name, key)
        return b

    for role in ("P", "D"):
        argv = blob(role + "-argv.sh")
        env = blob(role + "-settings.json")
        assert all(
            not any(
                w in key.upper()
                for w in (
                    "TOKEN",
                    "PASSWORD",
                    "SECRET",
                    "PRIVATE",
                    "CREDENTIAL",
                    "ACCESS_KEY",
                )
            )
            for key in json.loads(env)
        )
        profile = blob("effective.json") if (rd / "effective.json").exists() else None
        launches.append(
            dict(
                session=session,
                arm=name,
                role=role,
                source=arm["commit"],
                archived_command_line=argv.decode().strip(),
                argv=shlex.split(argv.decode()),
                recorded_environment=json.loads(env),
                effective=json.loads(profile)[role] if profile else None,
                argv_file_sha256=digest(argv),
                settings_file_sha256=digest(env),
            )
        )
    if (session, name, 1) not in index:
        continue
    for line_no, line in enumerate(blob("formal.jsonl").splitlines(keepends=True), 1):
        x = index.get((session, name, line_no))
        if not x or x["selected"] != "True":
            continue
        assert digest(line) == x["row_sha256"], (
            name,
            session,
            line_no,
            digest(line),
            x["row_sha256"],
        )
        source_count += 1
        w = json.loads(line)
        assert w["key"] == x["key"]
        case, rep = w["key"].rsplit("-", 1)
        for row in samples_out:
            if case != row["identity"]["case"] or name not in row["running"]:
                continue
            req = w["requests"][int(row["identity"]["idx"])]
            assert (
                req["status"] == "PASS"
                and sha(req["ids"])
                == row["identity"][
                    "ref_sha" if name == row["identity"]["baseline"] else "test_sha"
                ]
            )
            row["running"][name].append(
                dict(
                    round=int(rep) + 1,
                    ids=req["ids"],
                    session=session,
                    row_sha256=x["row_sha256"],
                    request_index=req["j"],
                )
            )
assert source_count == 280 and len(launches) == 38
for sample in samples_out:
    row = sample["identity"]
    for values in sample["running"].values():
        assert sorted(v["round"] for v in values) == [1, 2, 3]
    x, y = [sample["running"][row[side]][0]["ids"] for side in ("baseline", "arm")]
    idx = next(i for i, p in enumerate(zip(x, y)) if p[0] != p[1])
    assert idx == int(row["first_different_position_0"])
    sample["fixed_history"] = x[:idx]
    sample["first_ids"] = [x[idx], y[idx]]
print(
    json.dumps(
        dict(launches=launches, samples=samples_out, window_checks=source_count),
        separators=(",", ":"),
    )
)
