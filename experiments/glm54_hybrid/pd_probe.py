"""Resolve installed PD classes in a disposable process. Never construct an engine."""

from __future__ import annotations

import importlib
import json
import platform
from importlib import metadata
from pathlib import Path

CONNECTORS = (
    "MooncakeConnectorV2",
    "MooncakePullConnector",
    "MooncakeConnectorV1",
    "MooncakeHybridConnector",
    "MooncakeLayerwiseConnector",
    "MultiConnector",
    "NixlPullConnector",
)


def resolve(factory):
    result = {}
    for name in CONNECTORS:
        try:
            cls = factory.get_connector_class_by_name(name)
            result[name] = dict(
                implementation=f"{cls.__module__}.{cls.__name__}",
                hma_marker=any(base.__name__ == "SupportsHMA" for base in cls.__mro__),
            )
        except Exception as exc:
            # Some builds register lazy loaders even if the backend is not installed.
            result[name] = dict(error=type(exc).__name__)
    return result


def collect():
    versions = {"python": platform.python_version()}
    for package in (
        "torch",
        "torch-npu",
        "vllm",
        "vllm-ascend",
        "mooncake-transfer-engine",
        "memfabric-hybrid",
        "nixl",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    result = dict(
        versions=versions,
        hccn_conf=Path("/etc/hccn.conf").is_file(),
        transfer="NOT_RUN",
        engines={},
    )
    try:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        result["connectors"] = resolve(KVConnectorFactory)
    except Exception as exc:
        result["plugin_error"] = type(exc).__name__
    for module in ("mooncake.engine", "memfabric_hybrid"):
        try:
            getattr(importlib.import_module(module), "TransferEngine")
            result["engines"][module] = "IMPORT_OK"
        except Exception as exc:
            result["engines"][module] = type(exc).__name__
    return result


if __name__ == "__main__":
    Path("pd.json").write_text(json.dumps(collect()) + "\n")
