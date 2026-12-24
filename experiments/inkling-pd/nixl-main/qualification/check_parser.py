"""Optional CPU-only front-end CLI check. Replace serving only after argument parsing."""

import os
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from qualify import HERE, command, DATA, verify


def main():
    verify(HERE.parent, DATA)
    args = Namespace(
        source=Path(sys.argv[1]).resolve(),
        model=Path("/opt/rlt-runtime/models/inkling-mini-varloop"),
        port=23950,
        mode="all",
        transport="ipc",
    )
    native = sys.argv[2] == "native"
    os.environ["VLLM_PLUGINS"] = "" if native else "rlt"
    from vllm.entrypoints.cli.serve import ServeSubcommand

    if native:
        from vllm.entrypoints.cli.main import main as entrypoint
    else:
        from vllm_rlt.entrypoints.cli import main as entrypoint
        from race_scheduler import RaceScheduler

        assert RaceScheduler.__name__ == "RaceScheduler"
    for arm in ("S", "A") if native else ("F", "G", "lifecycle"):
        for role in ("P", "D"):
            argv, env, url, expected = command(args, arm, role, Path("out"))
            recorded = []

            def check(parsed):
                assert parsed.worker_extension_cls == "hooks.Qualification"
                assert not parsed.async_scheduling and parsed.tensor_parallel_size == 1
                assert parsed.num_gpu_blocks_override == expected["blocks"]
                assert parsed.kv_transfer_config.kv_role == expected["role"]
                if not native:
                    assert parsed.scheduler_cls == (
                        "race_scheduler.RaceScheduler"
                        if arm == "lifecycle"
                        else "vllm_rlt.core.pd_nixl.InklingNixlScheduler"
                    )
                assert ("hooks.ObserveHTTP" in parsed.middleware) == (arm == "F")
                recorded.append(True)

            with (
                patch.object(sys, "argv", ["vllm", *argv[3:]]),
                patch.object(ServeSubcommand, "cmd", staticmethod(check)),
            ):
                entrypoint()
            assert recorded == [True]
            print("PASS parsed", arm, role, url, flush=True)


if __name__ == "__main__":
    main()
