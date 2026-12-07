import csv
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from plan import BASE, HEAD, KIT, MODEL, SSD, VLLM, source, write


def command(*args):
    return subprocess.check_output(args, text=True, timeout=120).strip()


def fs(path):
    return command("findmnt", "-n", "-T", str(path), "-o", "FSTYPE,TARGET,SOURCE")


def idle(gpus):
    for gpu in gpus:
        procs = command(
            "nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"
        ).strip()
        if procs:
            raise RuntimeError(f"GPU {gpu} has compute processes: {procs}")


def run(out, gpus):
    import torch
    import flashinfer
    from vllm import _version
    from vllm.v1.worker.gpu import model_runner

    assert Path(sys.prefix) == SSD / "venv" and len(set(gpus)) == 2
    mount = fs(SSD)
    if "fuse" in mount.lower() or not os.path.ismount("/workspace"):
        raise ValueError("SSD/volume mount")
    idle(gpus)
    hardware = []
    for gpu in gpus:
        info = next(
            csv.reader(
                [
                    command(
                        "nvidia-smi",
                        "-i",
                        gpu,
                        "--query-gpu=name,memory.total,uuid,driver_version",
                        "--format=csv,noheader,nounits",
                    )
                ]
            )
        )
        assert "H100" in info[0] and int(info[1]) >= 79000, info
        hardware.append(info)
    assert torch.cuda.device_count() == 2
    assert all(torch.cuda.get_device_capability(i) == (9, 0) for i in range(2))
    assert all(torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2))
    (out / "topology.txt").write_text(command("nvidia-smi", "topo", "-m"))
    links = command("nvidia-smi", "nvlink", "-s")
    (out / "nvlink.txt").write_text(links)
    import re

    topo = (out / "topology.txt").read_text().splitlines()
    hdr = topo[0].split()
    row = next(x.split() for x in topo if x.split()[:1] == ["GPU" + gpus[0]])
    assert re.fullmatch(r"NV[1-9][0-9]*", row[1 + hdr.index("GPU" + gpus[1])]), row
    model_dir = SSD / "models/inkling-mini-varloop"
    for directory in (model_dir, SSD / "venv", source("A"), source("U"), KIT):
        if "fuse" in fs(directory).lower():
            raise ValueError(f"run kit/environment on local SSD: {directory}")
    for name, revision in (("tp-padding", HEAD), ("upstream", BASE)):
        assert (SSD / "manifest" / (name + ".commit")).read_text().strip() == revision
        for file, expected in json.loads(
            (KIT / "manifest" / (name + ".json")).read_text()
        ).items():
            assert (
                hashlib.sha256(
                    (SSD / "repos" / ("rlt-" + name) / file).read_bytes()
                ).hexdigest()
                == expected
            ), file
    subprocess.run(
        ["sha256sum", "--quiet", "-c", KIT / "manifest/MODEL-SHA256SUMS"],
        cwd=model_dir,
        check=True,
    )
    lock = dict(
        x.split("==", 1)
        for x in (KIT / "manifest/requirements.lock").read_text().splitlines()
        if "==" in x
    )
    versions = {
        p: md.version(p)
        for p in ("torch", "vllm", "flashinfer-python", "humming-kernels")
    }
    provenance = json.loads((SSD / "manifest/source.json").read_text())
    assert provenance["model_revision"] == MODEL
    (ext,) = (source("A") / "vllm_rlt").glob("_C*.so")
    assert (
        hashlib.sha256(ext.read_bytes()).hexdigest() == provenance["extension_sha256"]
    )
    sm = command("cuobjdump", "--list-elf", str(ext))
    (out / "extension-sm.txt").write_text(sm)
    assert re.search(r"\.sm_90a?\.", sm), "Hopper extension cubin missing"
    versions["vllm-rlt"] = md.Distribution.at(
        source("A") / "vllm_rlt-0.2.0.dist-info"
    ).version
    for k, v in versions.items():
        assert v.split("+")[0] == lock[k].split("+")[0], (k, v, lock[k])
    assert VLLM.startswith(_version.__commit_id__.lstrip("g"))
    for arm in ("D", "U", "A"):
        repo = source(arm)
        code = (
            "import importlib.util; assert importlib.util.find_spec('vllm_rlt') is None"
            if not repo
            else "import vllm_rlt,vllm_rlt._C;from pathlib import Path;assert Path(vllm_rlt.__file__).is_relative_to("
            + repr(str(repo))
            + ")"
        )
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=SSD,
            env=dict(
                os.environ,
                PYTHONPATH=str(repo or ""),
                VLLM_PLUGINS="rlt" if repo else "",
            ),
            check=True,
        )
    write(
        out / "environment.json",
        dict(
            gpus=hardware,
            driver_cuda=command("nvidia-smi"),
            toolkit=command("nvcc", "--version"),
            versions=versions,
            torch_cuda=torch.version.cuda,
            python=sys.version,
            platform=platform.platform(),
            cpu=command("lscpu"),
            ram=command("free", "-b"),
            disks=command("df", "-B1", str(SSD), "/workspace"),
            mounts=[mount, fs(model_dir), fs("/workspace")],
            nccl=torch.cuda.nccl.version(),
            flashinfer=flashinfer.__file__,
            model_runner=model_runner.__file__,
        ),
    )
    write(
        out / "source-revisions.json",
        dict(head=HEAD, base=BASE, vllm=VLLM, model=MODEL),
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            __file__,
            "nccl",
        ],
        check=True,
        timeout=150,
    )


if __name__ == "__main__":
    import torch
    from datetime import timedelta
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=45))
    try:
        x = torch.tensor([rank + 1.0], device="cuda")
        dist.all_reduce(x)
        assert x.item() == 3
        print(f"rank {rank} SM90 device kernel and NCCL sum verified", flush=True)
    finally:
        dist.destroy_process_group()
