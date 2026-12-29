"""Export a single rank-zero trace after the benchmark engine has exited."""

import json
import subprocess
from pathlib import Path

IMAGE = "sha256:610e840d68693813e7fd84a4950b39006e6a722c11c00a2ba02c0ae428188bff"
MOUNT = (Path("/home/extra"), Path("/models"))


def inside(path):
    return MOUNT[1] / path.relative_to(MOUNT[0])


def helper(cid, folder, module, *args):
    return [
        "docker",
        "exec",
        "-w",
        str(inside(folder.parents[1] / "tools")),
        "-e",
        f"W_RUN={inside(folder)}",
        "-e",
        "ASCEND_RT_VISIBLE_DEVICES=0",
        "-e",
        f"ASCEND_PROCESS_LOG_PATH={inside(folder / 'ascend')}",
        "-e",
        "HF_HUB_OFFLINE=1",
        cid,
        "python3",
        "-B",
        "-u",
        "-m",
        f"experiments.glm54_w.{module}",
        *args,
    ]


def export_one(cid, folder, label):
    log = folder / (label + ".export.log")
    cmd = helper(cid, folder, "profile_report", str(inside(folder / "traces" / label)))
    with log.open("x") as dst:
        rc = subprocess.run(cmd, stdout=dst, stderr=subprocess.STDOUT, check=False).returncode
    with log.open(errors="replace") as src:
        for line in src:
            if rc == 0 and line.startswith("EXPORT_JSON="):
                return json.loads(line.split("=", 1)[1])
    return {"status": "REVIEW", "export_exit": rc, "gaps": ["inspect_export_log"]}
