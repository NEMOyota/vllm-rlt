"""Read installed GLM-5.4 interfaces without executing model or checkpoint code."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PLUGINS = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
ARCHS = ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration")
BUILD = Path("/usr/share/vllm-ascend/build-info.json")
SOURCES = (
    "models/glm54/model.py",
    "models/glm54/loop.py",
    "models/glm54/multimodal.py",
    "models/glm54/layout.py",
    "models/glm54/config.py",
    "attention/sfa_v1.py",
    "worker/v2/model_states/default.py",
    "worker/v2/model_states/__init__.py",
)
CLASSES = {
    "Glm54Model",
    "Glm54ForCausalLM",
    "Glm54ForConditionalGeneration",
    "Glm54LaterCycleLayer",
    "DampGate",
    "LoopKVCache",
    "LoopAttentionImpl",
    "Glm54Layout",
    "AscendSFAImpl",
    "AscendModelState",
}
METHODS = {
    "_run_layers",
    "_finish_region",
    "forward",
    "load_weights",
    "prepare_attn",
    "prepare_inputs_embeds",
    "dummy_inputs_embeds",
    "_get_indexcache_topk_indices",
    "_update_indexcache_topk_indices",
    "physical_layer",
    "get_model_state_cls",
    "_resolve_ascend_model_state_cls",
    "init_asecnd_model_state",
    "use_model_rope",
    "interleaved_rope",
    "expand_loop_moe_calls",
    "expand_glm54_config",
}
FIELD = re.compile("topk|indexer|rope|damp|gate|loop|impl|source|language_model|model_cls|moe")
N_A = "N/A"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(value: Any) -> str:
    """Restrict values from version files, package metadata and device names."""
    return value if isinstance(value, str) and re.fullmatch(r"[\w.+-]{1,88}", value) else N_A


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], stderr=subprocess.DEVNULL, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_signatures(path: Path) -> list[str]:
    """No source bodies, default values, string literals or absolute paths in reports."""
    if not path.is_file():
        return [f"{path.name} missing"]
    lines = [f"{path.parent.name}/{path.name} sha256={digest(path)}"]
    try:
        tree = ast.parse(path.read_bytes())
    except (SyntaxError, UnicodeError) as error:
        return [*lines, type(error).__name__]
    for node in tree.body:
        methods = [node]
        if isinstance(node, ast.ClassDef):
            if node.name not in CLASSES:
                if path.parent.name == "glm54":
                    lines.append(f"class {node.name}")
                continue
            bases = [
                b.id if isinstance(b, ast.Name) else b.attr
                for b in node.bases
                if isinstance(b, (ast.Name, ast.Attribute))
            ]
            lines.append(f"class {node.name}({', '.join(bases)})")
            fields = {
                n.attr
                for n in ast.walk(node)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
                and FIELD.search(n.attr)
            }
            if fields:
                lines.append("  self: " + ", ".join(sorted(fields)))
            methods = node.body
        for fn in methods:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in METHODS:
                continue
            args = fn.args
            parts = [arg.arg for arg in args.posonlyargs + args.args]
            for i in range(len(args.defaults)):
                parts[-1 - i] += "=?"
            if args.posonlyargs:
                parts.insert(len(args.posonlyargs), "/")
            if args.vararg or args.kwonlyargs:
                parts.append("*" + (args.vararg.arg if args.vararg else ""))
            parts.extend(
                a.arg + ("=?" if d else "")
                for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
            )
            if args.kwarg:
                parts.append("**" + args.kwarg.arg)
            lines.append(f"  L{fn.lineno} {fn.name}({', '.join(parts)})")
    return lines


def checkpoint(model: Path | None) -> dict[str, Any]:
    if model is None or not model.is_dir():
        return {"errors": ["missing_local_model"]}
    files = (
        "config.json",
        "quant_model_description.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    errors: list[str] = []
    info: dict[str, Any] = {"errors": errors}
    try:
        hashes = {name: digest(model / name) for name in files if (model / name).is_file()}
        info["sha256"] = hashes
        config = json.loads((model / "config.json").read_bytes())
        text = config.get("text_config", config)
        keys = (
            "num_hidden_layers",
            "loop_prelude_layers",
            "loop_layers",
            "loop_cycles",
            "loop_coda_layers",
            "loop_swa_window",
            "index_topk",
        )
        info["geometry"] = {k: text[k] for k in keys if type(text.get(k)) is int}
        if text.get("model_type", config.get("model_type")) not in ("glm_loop", "glm_loop_text"):
            errors.append("unexpected_model_type")
        if tuple(text.get(k) for k in keys[:5]) != (78, 26, 28, 2, 24):
            errors.append("unexpected_loop_geometry")
        kinds = text.get("indexer_types") or []
        if isinstance(kinds, list):
            info["physical_indexers"] = "".join(
                "F" if k == "full" else "S" if k == "shared" else "?" for k in kinds[:128]
            )
        if "quant_model_description.json" not in hashes:
            errors.append("missing_modelslim_descriptor")
        else:
            with (model / "quant_model_description.json").open("rb") as desc:
                info["w4a8_marker"] = any(b"W4A8" in line.upper() for line in desc)
            if not info["w4a8_marker"]:
                errors.append("no_w4a8_marker")
        if "model.safetensors.index.json" in hashes:
            index = json.loads((model / "model.safetensors.index.json").read_bytes())
            names = set(index["weight_map"].values())
            if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
                raise ValueError("unexpected shard name")
            shards = [model / name for name in sorted(names)]
        else:
            shards = sorted(model.glob("*.safetensors"))
        sizes = {p.name: p.stat().st_size if p.is_file() else 0 for p in shards}
        if not sizes or not all(sizes.values()):
            errors.append("missing_or_empty_weights")
        info.update(
            shards=len(sizes),
            shard_bytes=sum(sizes.values()),
            names_sizes_sha256=hashlib.sha256(json.dumps(sizes).encode()).hexdigest(),
        )
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        errors.append(f"bad_checkpoint_{type(exc).__name__}")
    return info


def npu_snapshot(run: Path, label: str) -> dict[str, Any]:
    """Keep process names, PCI addresses and the full device inventory local."""
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": type(exc).__name__}
    (run / f"npu-{label}.log").write_bytes(result.stdout + result.stderr)
    output, _, processes = result.stdout.decode(errors="replace").partition("Process id")
    devices = re.findall(r"\|\s*\d+\s+(9\d\d[A-Z]\d*)\s*\|\s*(\w+)", output)
    hbm = re.findall(r"(\d+)\s*/\s*(\d{5,6})\s*\|\s*$", output, re.MULTILINE)
    info: dict[str, Any] = {
        "exit": result.returncode,
        "model_health": devices,
        "processes_seen": bool(re.search(r"\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|", processes)),
    }
    if label == "before":
        try:
            topo = subprocess.run(
                ["npu-smi", "info", "-t", "topo"], capture_output=True, timeout=10
            )
            (run / "topo.log").write_bytes(topo.stdout + topo.stderr)
            info["topo_exit"] = topo.returncode
            links = re.findall(
                r"\b(?:HCCS|PIX|PXB|PHB|SYS|NODE|SIO)\b", topo.stdout.decode(errors="replace")
            )
            info["topo_labels"] = sorted(set(links))
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["topo_status"] = type(exc).__name__
    if "HBM-Usage" in output:
        info["hbm_mib_used_total"] = [[int(u), int(t)] for u, t in hbm]
    return info


def installed(root: Path | None, build: Path) -> dict[str, Any]:
    versions: dict[str, Any] = {}
    for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "transformers"):
        try:
            versions[name] = identity(metadata.version(name))
        except metadata.PackageNotFoundError:
            versions[name] = N_A
    try:
        components = json.loads(build.read_bytes())["components"]
        for name in ("vllm", "vllm_ascend", "cann", "torch", "framework_pt_adapter"):
            item = components.get(name, {})
            versions[f"build.{name}"] = identity(item.get("version"))
            if "commit_sha" in item:
                versions[f"build.{name}.sha"] = identity(item["commit_sha"])
    except (OSError, KeyError, ValueError, AttributeError, TypeError):
        versions["build-info"] = N_A
    for name, path in (
        ("driver", Path("/usr/local/Ascend/driver/version.info")),
        (
            "cann",
            Path("/usr/local/Ascend/ascend-toolkit/latest")
            / f"{platform.machine()}-linux/ascend_toolkit_install.info",
        ),
    ):
        try:
            match = re.search(r"(?im)^version\s*=\s*([\w.+-]+)", path.read_text(errors="replace"))
            versions[name] = identity(match[1]) if match else N_A
        except OSError:
            versions[name] = N_A
    groups = ("vllm.platform_plugins", "vllm.general_plugins")
    versions["entry_points"] = {
        group: sorted(
            identity(ep.name)
            for ep in metadata.entry_points(group=group)
            if ep.name.startswith("ascend") or ep.name == "rlt"
        )
        for group in groups
    }
    if root is None:
        return {**versions, "source": N_A}
    versions["glm54_files"] = sorted(identity(p.name) for p in (root / "models/glm54").glob("*.py"))
    return versions


def fingerprint(run: Path, model: Path | None) -> dict[str, Any]:
    spec = importlib.util.find_spec("vllm_ascend")
    root = Path(spec.origin).parent if spec and spec.origin else None
    status = git("status", "--porcelain")
    branch = git("branch", "--show-current")
    image = os.getenv("IMAGE_DIGEST", "")
    revision = os.getenv("MODEL_REVISION", "")
    config_id = os.getenv("IMAGE_CONFIG_ID", "")
    data: dict[str, Any] = {
        "git_sha": git("rev-parse", "HEAD"),
        "branch": branch if branch == "wip/glm54-npu-m1" else "other/detached",
        "dirty": bool(status) if status is not None else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "kernel": platform.release().split("-")[0],
        "image_config_id": config_id if re.fullmatch(r"sha256:[0-9a-f]{64}", config_id) else None,
        "image_digest": image if re.fullmatch(r"sha256:[0-9a-f]{64}", image) else None,
        "model_revision": revision if re.fullmatch(r"[0-9a-fA-F]{7,64}", revision) else None,
        "before": npu_snapshot(run, "before"),
        "checkpoint": checkpoint(model),
        "packages": installed(root, BUILD),
        "interfaces": [],
    }
    if root:
        (run / "package_path.txt").write_text(str(root))
        for name in SOURCES:
            try:
                data["interfaces"].extend(source_signatures(root / name))
            except OSError as error:
                data["interfaces"].append(f"{name} {type(error).__name__}")
    signatures = "\n".join(data["interfaces"])
    required = (
        "Glm54Model(",
        "_run_layers(",
        "_finish_region(",
        "DampGate(",
        "Glm54ForConditionalGeneration(",
        "AscendSFAImpl(",
        "topk_indices_buffer",
        "prepare_attn(",
        "prepare_inputs_embeds(",
    )
    data["unresolved"] = [name for name in required if name not in signatures]
    return data


def probe_platform(out: Path) -> None:
    """Run in a fresh interpreter because vLLM caches plugin selection."""
    from vllm.platforms import current_platform

    info: dict[str, Any] = {"device": identity(current_platform.device_type)}
    if os.environ["VLLM_PLUGINS"] and info["device"] == "npu":
        import torch
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        npu = getattr(torch, "npu")
        info["npu_count"] = npu.device_count()
        if info["npu_count"] == 8:
            info["device_names"] = [
                identity(npu.get_device_name(i).replace(" ", "")) for i in range(8)
            ]
        info["registry"] = {}
        for arch in ARCHS:
            obj = ModelRegistry.models.get(arch)
            name = getattr(obj, "module_name", "") + "." + getattr(obj, "class_name", "")
            info["registry"][arch] = identity(name)
        info["rlt_imported"] = "vllm_rlt" in sys.modules
    out.write_text(json.dumps(info))


if __name__ == "__main__":
    probe_platform(Path(sys.argv[1]))
