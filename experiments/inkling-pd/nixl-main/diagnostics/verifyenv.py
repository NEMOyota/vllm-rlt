import importlib.metadata as m
import os
import sys
import pathlib

print(sys.executable, sys.version)
for k in [
    "vllm",
    "torch",
    "torchvision",
    "pytest",
    "mypy",
    "triton",
    "transformers",
    "vllm-rlt",
]:
    print(k, m.version(k))
from vllm.v1.engine.core import EngineCore  # noqa: E402

assert EngineCore is not None
import torch  # noqa: E402
import vllm  # noqa: E402
import vllm_rlt  # noqa: E402
from vllm_rlt.core import pd_nixl  # noqa: E402

for mod in (vllm, vllm_rlt, pd_nixl):
    print(mod.__name__, mod.__file__)
assert (
    pathlib.Path(pd_nixl.__file__).resolve()
    == pathlib.Path.cwd() / "vllm_rlt/core/pd_nixl.py"
)
if expected := os.getenv("VLLM_SOURCE"):
    assert (
        pathlib.Path(vllm.__file__).resolve()
        == (pathlib.Path(expected) / "vllm" / "__init__.py").resolve()
    )
assert not torch.cuda.is_available()
assert torch.__version__ == "2.14.0+cpu"
assert m.version("vllm").startswith("0.35.0rc0")
print("Import OK, CPU only")
assert m.version("torchvision") == "0.29.2+cpu"
