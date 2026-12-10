"""Verify archive provenance, runtime inputs and all rank-local K3/K4 tensors."""

import hashlib
import importlib.metadata as md
import json
import tarfile
from pathlib import Path

import torch
import triton
from replay import OUT, RAW, diff

p = RAW.parent / "TP2-RAW-FIRST-OPERATOR.tgz"


def sha(f):
    with f.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


archive_hash = sha(p)
assert archive_hash == "6f5600ed924798a453bcf52dc3fc77ea5878ba69ca12ff7ba1c3d767ae4d1d62"
with tarfile.open(p) as t:
    for f in RAW.glob("*.pt"):
        with t.extractfile(f"raw-tp2/{f.name}") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == sha(f)
records = []
for rank in (0, 1):
    k3, k4 = (torch.load(OUT / f"{k}-r{rank}.pt", weights_only=True) for k in ("K3", "K4"))
    for k, z in k4.items():
        records.append(
            dict(
                rank=rank,
                arm=k[0],
                mode=k[1],
                rep=k[2],
                old_new=diff(z, k3[k]),
                vs_eager=diff(z, k4[k[0], "eager", 0]),
            )
        )
fp = []
for rank in (0, 1):
    for backend in ("K0", "K1", "K2-Lt", "K3", "K4"):
        saved = (
            OUT / "lt" / f"K2-r{rank}.pt" if backend == "K2-Lt" else OUT / f"{backend}-r{rank}.pt"
        )
        for (arm, mode, rep), value in torch.load(saved, weights_only=True).items():
            obj = torch.load(RAW / f"{arm}-s38-r{rank}.pt", map_location="cpu", weights_only=True)
            a = obj["taps"]["6/mlpblend.pair0"][:6].unsqueeze(0)
            w = obj["weights"]["down"][3:4].transpose(1, 2)
            ref = (a.double() @ w.double()).bfloat16()
            fp.append(
                dict(
                    backend=backend,
                    rank=rank,
                    arm=arm,
                    mode=mode,
                    rep=rep,
                    **diff(value[:, :6], ref),
                )
            )
(OUT / "fp64-live.json").write_text(json.dumps(fp))
(OUT / "real-cross.json").write_text(json.dumps(records))
(OUT / "environment.json").write_text(
    json.dumps(
        dict(
            gpu=torch.cuda.get_device_name(),
            sm=torch.cuda.get_device_capability(),
            torch=str(torch.__version__),
            triton=triton.__version__,
            vllm=md.version("vllm"),
            cuda=torch.version.cuda,
            archive_sha256=archive_hash,
            base="8388958292cc0fad05e630ef9bfb8dc3550108a2",
            old="6b013f57739fd3d7d3d009921b5391b27825cc49",
            new="caa1f515b05381754146a8a7db68a2012f903431",
            source_sha256=sha(Path(__file__).with_name("bi69655.py")),
        ),
        indent=2,
    )
)
